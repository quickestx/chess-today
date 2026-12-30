use shakmaty::{Chess, Color, Move, MoveList, Position, Role, Square};

use crate::tt::shakmaty_move_to_u16;

pub const MAX_PLY: usize = 256;
pub const MAX_HISTORY: i32 = 16_384;

pub type Killers = [[u16; 2]; MAX_PLY];
/// Indexed by [side][from_square][to_square]
pub type HistoryTable = [[[i32; 64]; 64]; 2];
/// Indexed by [prev_piece_role][prev_to_square] -> u16 move
pub type CounterMoves = [[u16; 64]; 6];

#[inline]
pub fn store_killer(killers: &mut Killers, ply: usize, mv_u16: u16) {
    if ply < MAX_PLY && killers[ply][0] != mv_u16 {
        killers[ply][1] = killers[ply][0];
        killers[ply][0] = mv_u16;
    }
}

#[inline]
pub fn store_countermove(countermoves: &mut CounterMoves, prev_mv: Option<&Move>, mv_u16: u16) {
    if let Some(prev) = prev_mv {
        let role_idx = prev.role() as usize - 1; // shakmaty::Role is 1..=6
        let to_idx = prev.to() as usize;
        countermoves[role_idx][to_idx] = mv_u16;
    }
}

#[inline]
fn update_history_entry(entry: &mut i32, bonus: i32) {
    let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
    *entry += clamped - (*entry * clamped.abs()) / MAX_HISTORY;
}

/// Call this on a quiet beta-cutoff!
/// `searched_quiets` = quiet moves tried in this node BEFORE the cutoff move.
pub fn update_history(
    history: &mut HistoryTable,
    side: Color,
    cutoff_mv: &Move,
    searched_quiets: &[Move],
    depth: i32,
) {
    let side_idx = side as usize;
    let bonus = (depth * depth).min(400);

    // Reward the cutoff move
    if let Some(from) = cutoff_mv.from() {
        update_history_entry(
            &mut history[side_idx][from as usize][cutoff_mv.to() as usize],
            bonus,
        );
    }

    // Penalize (malus) all quiet moves that failed before the cutoff
    for mv in searched_quiets {
        if let Some(from) = mv.from() {
            update_history_entry(
                &mut history[side_idx][from as usize][mv.to() as usize],
                -bonus,
            );
        }
    }
}

const fn role_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 100,
        Role::Knight => 300,
        Role::Bishop => 320,
        Role::Rook => 500,
        Role::Queen => 900,
        Role::King => 10_000,
    }
}

/// Static Exchange Evaluation: net material gain of a capture assuming
/// optimal recaptures. Returns 0 for non-captures.
pub fn see(pos: &Chess, mv: &Move) -> i32 {
    if !mv.is_capture() {
        return 0;
    }
    let Some(from) = mv.from() else {
        return 0;
    };
    let to = mv.to();
    let board = pos.board();

    let (captured_role, captured_sq) = if mv.is_en_passant() {
        (Role::Pawn, Square::from_coords(to.file(), from.rank()))
    } else {
        match mv.capture() {
            Some(role) => (role, to),
            None => return 0,
        }
    };

    let mut occupied = board.occupied();
    occupied.toggle(from);
    if mv.is_en_passant() {
        occupied.toggle(captured_sq);
        occupied.toggle(to);
    }

    let mut gains = [0i32; 32];
    gains[0] = role_value(captured_role);
    let mut depth = 0usize;
    let mut on_square = mv.promotion().unwrap_or(mv.role());
    let mut side = pos.turn().other();

    while depth < 30 {
        let attackers = board.attacks_to(to, side, occupied) & occupied;
        if attackers.is_empty() {
            break;
        }
        let mut chosen = None;
        for role in Role::ALL {
            let bits = attackers & board.by_role(role);
            if let Some(sq) = bits.first() {
                chosen = Some((role, sq));
                break;
            }
        }
        let Some((role, sq)) = chosen else {
            break;
        };
        depth += 1;
        gains[depth] = role_value(on_square) - gains[depth - 1];
        on_square = role;
        occupied.toggle(sq);
        side = side.other();
    }

    for d in (0..depth).rev() {
        gains[d] = gains[d].min(-gains[d + 1]);
    }
    gains[0]
}

#[inline]
pub fn score_move(
    pos: &Chess,
    mv: &Move,
    tt_move: Option<&Move>,
    ply_killers: [u16; 2],
    countermove: u16,
    history: &HistoryTable,
    side: Color,
) -> i32 {
    if tt_move.is_some_and(|tt| tt == mv) {
        return i32::MAX;
    }

    let mut score = 0;

    let victim = match mv {
        Move::EnPassant { .. } => Some(Role::Pawn),
        _ => mv.capture(),
    };

    if let Some(victim_role) = victim {
        let attacker_role = mv.role();
        let see_score = see(pos, mv);
        if see_score >= 0 {
            score = 100_000 + role_value(victim_role) * 10 - role_value(attacker_role) + see_score;
        } else {
            // Losing captures go below quiet moves (and stay ordered among themselves)
            score = -20_000 + see_score;
        }
    }

    if let Some(promo_role) = mv.promotion() {
        score += 150_000 + 10 * role_value(promo_role);
    }

    // Quiet moves: range [-16_384 .. +90_000], safely below captures (100_000+)
    if score == 0 {
        let mv_u16 = shakmaty_move_to_u16(*mv).get();
        if mv_u16 == ply_killers[0] {
            score = 90_000;
        } else if mv_u16 == ply_killers[1] {
            score = 80_000;
        } else if countermove != 0 && mv_u16 == countermove {
            score = 70_000;
        } else if let Some(from) = mv.from() {
            // Bounded in [-16_384, +16_384], never collides with killers/captures
            score = history[side as usize][from as usize][mv.to() as usize];
        }
    }

    score
}

/// Scores each move ONCE (O(N)) instead of inside the sort comparator (O(N log N)),
/// and uses incremental selection so early beta cutoffs skip sorting the tail!
#[allow(clippy::too_many_arguments)]
pub fn order_moves(
    pos: &Chess,
    moves: &mut MoveList,
    tt_move: Option<Move>,
    killers: &Killers,
    countermoves: &CounterMoves,
    prev_mv: Option<&Move>,
    history: &HistoryTable,
    side: Color,
    ply: usize,
) {
    let ply_killers = if ply < MAX_PLY { killers[ply] } else { [0, 0] };
    let countermove = match prev_mv {
        Some(prev) => countermoves[prev.role() as usize - 1][prev.to() as usize],
        None => 0,
    };

    // Pre-compute scores once on the stack (max legal moves in chess is 218)
    let mut scores = [0i32; 256];
    for (i, mv) in moves.iter().enumerate() {
        scores[i] = score_move(pos, mv, tt_move.as_ref(), ply_killers, countermove, history, side);
    }

    // Partial selection sort: picks the highest-scoring move into `moves[i]`
    // (When you switch to a move picker loop, you only pay for the moves you actually search!)
    let len = moves.len();
    for i in 0..len {
        let mut best_idx = i;
        let mut best_score = scores[i];
        for (j, &s) in scores.iter().enumerate().take(len).skip(i + 1) {
            if s > best_score {
                best_score = s;
                best_idx = j;
            }
        }
        if best_idx != i {
            moves.swap(i, best_idx);
            scores.swap(i, best_idx);
        }
    }
}
