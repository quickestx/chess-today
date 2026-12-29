pub const INF: i32 = 30_000;
pub const MATE_SCORE: i32 = 29_000;
pub const MATE_BOUND: i32 = 30_000;

use std::sync::atomic::AtomicBool;

use shakmaty::{EnPassantMode, Move, Position, zobrist::Zobrist128};

use crate::{
    moves, qsearch::qsearch, repetition::{RepHistory, is_repetition}, tt::{TTBound, TTEntry, TranspositionTable, probe_tt, shakmaty_move_to_u16, store_tt},
};

#[allow(clippy::too_many_arguments)]
pub fn negamax(
    alpha: i32,
    beta: i32,
    depth: u32,
    pos: shakmaty::Chess,
    ply: i32,
    node_count: &mut u64,
    stop: &AtomicBool,
    stopped: &mut bool,
    tt: &TranspositionTable,
    history: &mut RepHistory,
    root_len: usize,
) -> i32 {
    let score = negamax_impl(
        alpha, beta, depth, pos, ply, node_count, stop, stopped, tt, history, root_len,
    );
    history.pop();
    score
}

#[allow(clippy::too_many_arguments)]
fn negamax_impl(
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
    root_len: usize
) -> i32 {
    let pos_hash: u128 = pos.zobrist_hash::<Zobrist128>(EnPassantMode::Legal).into();
    history.push(pos_hash);

    if (*node_count & 2047) == 2047 {
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            *stopped = true;
            return 0;
        }
    }
    *node_count = node_count.saturating_add(1);

    if ply > 0 {
        if pos.halfmoves() >= 100 || is_repetition(history, pos_hash, pos.halfmoves(), root_len) {
            return 0;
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
        return qsearch(&pos, alpha, beta, tt, ply, node_count, stop, stopped);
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

    moves::order_moves(&mut legal_moves, tt_move);

    let mut best_score = -INF;
    let mut best_move: Option<u16> = None;
    let alpha_original = alpha;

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

        let score = -negamax(
            -beta,
            -alpha,
            depth.saturating_sub(r + 1),
            child,
            ply + 1,
            node_count,
            stop,
            stopped,
            tt,
            history,
            root_len
        );

        if *stopped {
            return 0;
        }

        if score > best_score {
            best_score = score;
            best_move = Some(shakmaty_move_to_u16(mov).get());
        }
        alpha = alpha.max(score);

        if alpha >= beta {
            break;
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

    return best_score;
}
