use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU16,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use shakmaty::{Chess, EnPassantMode, Move, MoveList, Position, Role, Square, zobrist::Zobrist128};

pub type TranspositionTable = Arc<[AtomicU64]>;

pub fn new_tt(entries: usize) -> TranspositionTable {
    let entries = entries.max(1);
    let slots: Vec<AtomicU64> = (0..entries).map(|_| AtomicU64::new(0)).collect();
    Arc::from(slots)
}

pub fn clear_tt(tt: &TranspositionTable) {
    for slot in tt.iter() {
        slot.store(0, Ordering::Relaxed);
    }
}

fn entry_index(hash: u128, len: usize) -> usize {
    (((hash & (u64::MAX as u128)) * (len as u128)) >> 64) as usize
}

pub fn shakmaty_move_to_u16(mov: shakmaty::Move) -> NonZeroU16 {
    let mut from: u16;
    let mut to: u16;
    let mut promotion: u16;

    from = mov.from().unwrap_or(Square::A1) as u16;
    to = mov.to() as u16;

    from &= 63;
    to &= 63;

    match mov.promotion() {
        None => {
            promotion = 0;
        }
        Some(promo) => {
            match promo {
                Role::Pawn => unreachable!(),
                Role::King => unreachable!(),
                Role::Queen => promotion = 0,
                Role::Rook => promotion = 1,
                Role::Bishop => promotion = 2,
                Role::Knight => promotion = 3,
            }
        }
    }

    promotion &= 3;

    return match NonZeroU16::new(promotion | to << 2 | from << 8) {
        Some(val) => val,
        None => unreachable!(),
    };
}

pub fn get_move_from_u16(_pos: &shakmaty::Chess, move_data: u16, legal_moves: &MoveList) -> Option<shakmaty::Move> {
    let mov = legal_moves
        .into_iter().cloned()
        .find(|mov| shakmaty_move_to_u16(mov.clone()).get() == move_data);

    mov
}

#[derive(Clone, Copy)]
pub enum TTBound {
    Exact,
    Alpha,
    Beta,
}

pub struct TTEntry {
    pub score: i16,
    pub best_move: u16,
    pub depth: u8,
    pub zobrist_data: u16,
    pub bound: TTBound,
}

pub fn tt_entry_struct_to_u64(entry: TTEntry) -> u64 {
    let bound_num: u8 = match entry.bound {
        TTBound::Exact => 0,
        TTBound::Alpha => 1,
        TTBound::Beta => 2,
    };

    entry.depth as u64
        | (entry.best_move as u64) << 8
        | (entry.score.cast_unsigned() as u64) << 24
        | (entry.zobrist_data as u64) << 40
        | ((bound_num << 6) as u64) << 56
}

pub fn u64_to_tt_entry_struct(packed: u64) -> TTEntry {
    TTEntry {
        depth: (packed & 0xFF) as u8,
        best_move: ((packed >> 8) & 0xFFFF) as u16,
        score: (((packed >> 24) & 0xFFFF) as u16).cast_signed(),
        zobrist_data: ((packed >> 40) & 0xFFFF) as u16,
        bound: match ((packed >> 62) & 0x3) as u8 {
            0 => TTBound::Exact,
            1 => TTBound::Alpha,
            2 => TTBound::Beta,
            _ => TTBound::Beta,
        },
    }
}

pub fn store_tt(tt: &TranspositionTable, hash: u128, mut entry: TTEntry) {
    if tt.is_empty() {
        return;
    }
    entry.zobrist_data = (hash >> 112) as u16;
    let idx = entry_index(hash, tt.len());
    tt[idx].store(tt_entry_struct_to_u64(entry), Ordering::Relaxed);
}

pub fn probe_tt(tt: &TranspositionTable, hash: u128) -> Option<TTEntry> {
    if tt.is_empty() {
        return None;
    }
    let idx = entry_index(hash, tt.len());
    let packed = tt[idx].load(Ordering::Relaxed);
    if packed == 0 {
        return None;
    }
    let entry = u64_to_tt_entry_struct(packed);
    if entry.zobrist_data != (hash >> 112) as u16 {
        return None;
    }
    Some(entry)
}

/// Reconstruct the principal variation from the transposition table.
///
/// `history` holds the Zobrist hashes of all positions in the current game up
/// to and including `pos`, so repetition counts include the actual game history.
pub fn pv_from_tt(
    tt: &TranspositionTable,
    pos: &Chess,
    max_len: usize,
    history: &[u128],
) -> Vec<Move> {
    let mut pv = Vec::new();
    let mut cur = pos.clone();

    let mut counts: HashMap<u128, u8> = HashMap::new();
    for &hash in history {
        *counts.entry(hash).or_insert(0) += 1;
    }

    let mut pv_seen: HashSet<u128> = HashSet::new();
    pv_seen.insert(cur.zobrist_hash::<Zobrist128>(EnPassantMode::Legal).into());

    for _ in 0..max_len {
        let hash: u128 = cur.zobrist_hash::<Zobrist128>(EnPassantMode::Legal).into();

        // Do not extend a PV from a terminal or drawn position.
        let legal_moves = cur.legal_moves();
        if legal_moves.is_empty()
            || cur.halfmoves() >= 100
            || counts.get(&hash).copied().unwrap_or(0) >= 3
        {
            break;
        }

        let Some(entry) = probe_tt(tt, hash) else {
            break;
        };
        if entry.best_move == 0 {
            break;
        }
        let Some(mv) = get_move_from_u16(&cur, entry.best_move, &legal_moves) else {
            break;
        };

        let mut next = cur.clone();
        next.play_unchecked(mv.clone());
        let next_hash: u128 = next.zobrist_hash::<Zobrist128>(EnPassantMode::Legal).into();

        // Do not follow TT cycles or repeat a position inside the PV.
        if pv_seen.contains(&next_hash) {
            break;
        }

        pv.push(mv);
        pv_seen.insert(next_hash);
        let count = counts.entry(next_hash).or_insert(0);
        *count = count.saturating_add(1);
        cur = next;
    }

    pv
}
