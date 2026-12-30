use std::sync::atomic::AtomicBool;

use shakmaty::{Board, Chess, EnPassantMode, Move, MoveList, Position, Role, zobrist::Zobrist128};

use crate::{
    eval,
    moves::{self, CounterMoves, HistoryTable},
    tt::{TTBound, TranspositionTable, probe_tt, shakmaty_move_to_u16},
};

const fn max_piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 94,
        Role::Knight => 337,
        Role::Bishop => 365,
        Role::Rook => 512,
        Role::Queen => 1025,
        Role::King => 0,
    }
}

const DELTA_MARGIN: i32 = 200; // Covers PST swings (~50-130 cp) + king shield (25 cp)

fn is_late_endgame(board: &Board) -> bool {
    let phase = board.knights().count()
        + board.bishops().count()
        + 2 * board.rooks().count()
        + 4 * board.queens().count();

    // Disable when total material is <= 1 Rook or 2 minor pieces
    if phase <= 4 {
        return true;
    }

    // Also disable if either side is down to only pawns (prevents missing stalemate/insufficient-material tricks)
    let white_pieces = board.white() & !board.pawns() & !board.kings();
    let black_pieces = board.black() & !board.pawns() & !board.kings();
    white_pieces.is_empty() || black_pieces.is_empty()
}

#[allow(clippy::too_many_arguments)]
pub fn qsearch(
    pos: &Chess,
    mut alpha: i32,
    mut beta: i32,
    tt: &TranspositionTable,
    ply: i32,
    node_count: &mut u64,
    stop: &AtomicBool,
    stopped: &mut bool,
    killers: &moves::Killers,
    countermoves: &CounterMoves,
    history_table: &HistoryTable,
    prev_mv: Option<&Move>,
) -> i32 {
    if (*node_count & 2047) == 2047
        && stop.load(std::sync::atomic::Ordering::Relaxed)
    {
        *stopped = true;
        return 0;
    }
    *node_count = node_count.saturating_add(1);

    let in_check = pos.is_check();

    let mut stand_pat = 0;
    if !in_check {
        stand_pat = eval::evaluate(pos);
        if stand_pat >= beta {
            return beta;
        }
        alpha = alpha.max(stand_pat);
    }

    let pos_hash: u128 = pos.zobrist_hash::<Zobrist128>(EnPassantMode::Legal).into();

    let mut tt_move_u16: u16 = 0;
    if let Some(entry) = probe_tt(tt, pos_hash) {
        tt_move_u16 = entry.best_move;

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

    let can_delta_prune = !in_check && alpha.abs() < 28_744 && !is_late_endgame(pos.board());

    if can_delta_prune {
        let promo_rank = match pos.turn() {
            shakmaty::Color::White => shakmaty::Bitboard::from_rank(shakmaty::Rank::Seventh),
            shakmaty::Color::Black => shakmaty::Bitboard::from_rank(shakmaty::Rank::Second),
        };

        let has_promoting_pawn =
            !(pos.board().pawns() & pos.board().by_color(pos.turn()) & promo_rank).is_empty();

        let big_delta = max_piece_value(shakmaty::Role::Queen)
            + if has_promoting_pawn {
                max_piece_value(shakmaty::Role::Queen) - max_piece_value(shakmaty::Role::Pawn)
            } else {
                0
            };

        if stand_pat + big_delta < alpha {
            return alpha;
        }
    }

    let mut moves: MoveList;

    if !in_check {
        moves = pos.capture_moves();
        moves.extend(pos.promotion_moves());
    } else {
        moves = pos.legal_moves();
    }
    let tt_move: Option<Move> = if tt_move_u16 != 0 {
        moves
            .iter()
            .find(|mv| shakmaty_move_to_u16(**mv).get() == tt_move_u16)
            .cloned()
    } else {
        None
    };

    moves::order_moves(
        pos,
        &mut moves,
        tt_move,
        killers,
        countermoves,
        prev_mv,
        history_table,
        pos.turn(),
        ply as usize,
    );

    for mov in moves {
        if can_delta_prune {
            let cap_val = mov.capture().map_or(0, max_piece_value);
            let promo_val = mov.promotion().map_or(0, |r| {
                max_piece_value(r) - max_piece_value(shakmaty::Role::Pawn)
            });

            if stand_pat + cap_val + promo_val + DELTA_MARGIN < alpha {
                continue;
            }
        }

        let mut child = pos.clone();
        child.play_unchecked(mov);

        let score = -qsearch(
            &child,
            -beta,
            -alpha,
            tt,
            ply + 1,
            node_count,
            stop,
            stopped,
            killers,
            countermoves,
            history_table,
            Some(&mov),
        );
        if score >= beta {
            return beta;
        }
        alpha = alpha.max(score);
        if *stopped {
            return 0;
        }
    }

    alpha
}
