pub const INF: i32 = 30_000;
pub const MATE_SCORE: i32 = 29_000;
pub const MATE_BOUND: i32 = 30_000;

const CONTEMPT: i32 = 20;

#[inline]
fn draw_score(ply: i32) -> i32 {
    if (ply & 1) == 0 {
        -CONTEMPT // Root player dislikes a draw (-20 cp)
    } else {
        CONTEMPT // Opponent's POV: +20 cp = -20 cp for root player
    }
}

use std::sync::atomic::AtomicBool;

use shakmaty::{EnPassantMode, Move, Position, zobrist::Zobrist128};

use crate::{
    eval,
    moves::{self, CounterMoves, HistoryTable, Killers},
    qsearch::qsearch,
    repetition::{RepHistory, is_repetition},
    tt::{TTBound, TTEntry, TranspositionTable, probe_tt, shakmaty_move_to_u16, store_tt},
};

#[allow(clippy::too_many_arguments)]
pub fn negamax(
    mut alpha: i32,
    mut beta: i32,
    depth: u32,
    pos: shakmaty::Chess,
    ply: i32,
    node_count: &mut u64,
    stop: &AtomicBool,
    stopped: &mut bool,
    tt: &TranspositionTable,
    history: &mut RepHistory,
    root_len: usize,
    killers: &mut Killers,
    countermoves: &mut CounterMoves,
    history_table: &mut HistoryTable,
    prev_mv: Option<&Move>,
    do_null: bool,
) -> i32 {
    let pos_hash: u128 = pos.zobrist_hash::<Zobrist128>(EnPassantMode::Legal).into();
    history.push(pos_hash);

    let score = (|| {
        if (*node_count & 2047) == 2047 {
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                *stopped = true;
                return 0;
            }
        }
        *node_count = node_count.saturating_add(1);

        if ply > 0 {
            if pos.halfmoves() >= 100 || is_repetition(history, pos_hash, pos.halfmoves(), root_len)
            {
                return draw_score(ply);
            }
        }

        let mut tt_move_u16: u16 = 0;
        if let Some(entry) = probe_tt(tt, pos_hash) {
            tt_move_u16 = entry.best_move;

            if entry.depth as u32 >= depth {
                let score = entry.score as i32;
                match entry.bound {
                    TTBound::Exact => return score,
                    TTBound::Alpha => {
                        beta = beta.min(score);
                    }
                    TTBound::Beta => {
                        alpha = alpha.max(score);
                    }
                }
                if alpha >= beta {
                    return score;
                }
            }
        }

        if depth == 0 {
            return qsearch(
                &pos,
                alpha,
                beta,
                tt,
                ply,
                node_count,
                stop,
                stopped,
                killers,
                countermoves,
                history_table,
                prev_mv,
            );
        }

        // Null-Move Pruning (NMP)
        let in_check = pos.is_check();
        let is_pv = beta - alpha > 1;
        let us = pos.board().by_color(pos.turn());
        let has_non_pawn_material = (us & !pos.board().pawns() & !pos.board().kings()).any();

        if do_null && !in_check && !is_pv && depth >= 3 && has_non_pawn_material {
            let static_eval = eval::evaluate(&pos);
            if static_eval >= beta {
                if let Ok(null_pos) = pos.clone().swap_turn() {
                    let r = 2 + (depth >= 6) as u32;
                    let null_depth = depth.saturating_sub(1 + r);

                    let null_score = -negamax(
                        -beta,
                        -beta + 1,
                        null_depth,
                        null_pos,
                        ply + 1,
                        node_count,
                        stop,
                        stopped,
                        tt,
                        history,
                        root_len,
                        killers,
                        countermoves,
                        history_table,
                        None,
                        false,
                    );

                    if *stopped {
                        return 0;
                    }

                    if null_score >= beta {
                        if null_score >= MATE_SCORE - 256 {
                            return beta;
                        }
                        return null_score;
                    }
                }
            }
        }

        let mut legal_moves = pos.legal_moves();

        if legal_moves.is_empty() {
            if pos.is_check() {
                return -MATE_SCORE + ply;
            }
            return 0;
        }

        let tt_move: Option<Move> = if tt_move_u16 != 0 {
            legal_moves
                .iter()
                .find(|mv| shakmaty_move_to_u16((*mv).clone()).get() == tt_move_u16)
                .cloned()
        } else {
            None
        };

        moves::order_moves(
            &pos,
            &mut legal_moves,
            tt_move,
            killers,
            countermoves,
            prev_mv,
            history_table,
            pos.turn(),
            ply as usize,
        );

        let mut best_score = -INF;
        let mut best_move: Option<u16> = None;
        let alpha_original = alpha;
        let mut searched_quiets: Vec<Move> = Vec::new();

        for (i, mov) in legal_moves.into_iter().enumerate() {
            let mut child = pos.clone();
            child.play_unchecked(mov); // Move came from Legal Moves. We do not need to check for legality again.

            let r: u32;
            if depth >= 3 && i >= 3 {
                if !mov.is_capture() && !mov.is_promotion() && !child.is_check() {
                    r = 2
                } else {
                    r = 0;
                }
            } else {
                r = 0;
            }
            let mut score;
            if r > 0 {
                score = -negamax(
                    -alpha - 1,
                    -alpha,
                    depth.saturating_sub(r + 1),
                    child.clone(),
                    ply + 1,
                    node_count,
                    stop,
                    stopped,
                    tt,
                    history,
                    root_len,
                    killers,
                    countermoves,
                    history_table,
                    Some(&mov),
                    true,
                );
                if !*stopped && score > alpha {
                    score = -negamax(
                        -beta,
                        -alpha,
                        depth - 1,
                        child,
                        ply + 1,
                        node_count,
                        stop,
                        stopped,
                        tt,
                        history,
                        root_len,
                        killers,
                        countermoves,
                        history_table,
                        Some(&mov),
                        true,
                    );
                }
            } else {
                score = -negamax(
                    -beta,
                    -alpha,
                    depth - 1,
                    child,
                    ply + 1,
                    node_count,
                    stop,
                    stopped,
                    tt,
                    history,
                    root_len,
                    killers,
                    countermoves,
                    history_table,
                    Some(&mov),
                    true,
                );
            }

            let is_quiet = !mov.is_capture() && !mov.is_promotion();

            if *stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = Some(shakmaty_move_to_u16(mov).get());
            }
            alpha = alpha.max(score);

            if alpha >= beta {
                if is_quiet {
                    let mv_u16 = crate::tt::shakmaty_move_to_u16(mov.clone()).get();
                    moves::store_killer(killers, ply as usize, mv_u16);
                    moves::store_countermove(countermoves, prev_mv, mv_u16);
                    moves::update_history(
                        history_table,
                        pos.turn(),
                        &mov,
                        &searched_quiets,
                        depth as i32,
                    );
                }
                break;
            }

            if is_quiet {
                searched_quiets.push(mov);
            }
        }

        if *stopped {
            return 0;
        }

        let bound = if best_score <= alpha_original {
            TTBound::Alpha
        } else if best_score >= beta {
            TTBound::Beta
        } else {
            TTBound::Exact
        };

        let tt_entry = TTEntry {
            score: best_score as i16,
            best_move: best_move.unwrap_or(0),
            depth: depth as u8,
            zobrist_data: 0,
            bound,
        };

        store_tt(tt, pos_hash, tt_entry);

        best_score
    })();

    history.pop();
    score
}
