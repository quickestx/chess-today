use std::sync::atomic::AtomicBool;

use shakmaty::{Chess, EnPassantMode, Move, MoveList, Position, zobrist::Zobrist128};

use crate::{
    eval, moves,
    tt::{TTBound, TranspositionTable, probe_tt, shakmaty_move_to_u16},
};

pub fn qsearch(
    pos: &Chess,
    mut alpha: i32,
    mut beta: i32,
    tt: &TranspositionTable,
    ply: i32,
    node_count: &mut u64,
    stop: &AtomicBool,
    stopped: &mut bool,
) -> i32 {
    if (*node_count & 2047) == 2047 {
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            *stopped = true;
            return 0;
        }
    }
    *node_count = node_count.saturating_add(1);

    let in_check = pos.is_check();

    if !in_check {
        let stand_pat = eval::evaluate(pos);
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
            .find(|mv| shakmaty_move_to_u16((*mv).clone()).get() == tt_move_u16)
            .cloned()
    } else {
        None
    };

    moves::order_moves(&mut moves, tt_move);

    for mov in moves {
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
        );
        if score >= beta {
            return beta;
        }
        alpha = alpha.max(score);
        if *stopped {
            return 0;
        }
    }

    return alpha;
}
