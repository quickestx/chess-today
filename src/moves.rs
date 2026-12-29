use shakmaty::{Move, MoveList, Role};
use std::cmp::Reverse;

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

pub fn score_move(mv: &Move, tt_move: Option<&Move>) -> i32 {
    if tt_move.is_some_and(|tt| tt == mv) {
        return i32::MAX;
    }

    let mut score = 0;

    let victim = match mv {
        Move::EnPassant { .. } => Some(Role::Pawn), // en passant always captures a pawn
        _ => mv.capture(),                          // returns Option<Role> for captures
    };

    if let Some(victim_role) = victim {
        let attacker_role = mv.role(); // moved piece role
        // MVV-LVA: prioritize high-value victims, break ties with low-value attackers
        score += 10_000 + role_value(victim_role) * 10 - role_value(attacker_role);
    }

    if let Some(promo_role) = mv.promotion() {
        score += 15_000 + 10*role_value(promo_role);
    }

    score
}

pub fn order_moves(moves: &mut MoveList, tt_move: Option<Move>) {
    moves.sort_unstable_by_key(|mv| Reverse(score_move(mv, tt_move.as_ref())));
}
