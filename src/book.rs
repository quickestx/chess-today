use std::{
    fs,
    path::{Path, PathBuf},
};

use shakmaty::{Chess, EnPassantMode, Move, Position, Role, Square, uci::UciMove, zobrist::Zobrist64};

/// Read-only memory image of a Polyglot opening book (.bin).
pub struct PolyglotBook {
    data: Vec<u8>,
}

impl PolyglotBook {
    pub fn open(path: impl AsRef<Path>) -> Option<Self> {
        let data = fs::read(path).ok()?;
        if data.len() < 16 {
            return None;
        }
        Some(Self { data })
    }

    /// Loads the first `.bin` file found in `books/` (sorted by filename).
    pub fn load_default() -> Option<Self> {
        let entries: Vec<PathBuf> = fs::read_dir(Path::new("books"))
            .ok()?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| {
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"))
            })
            .collect();
        let mut entries = entries;
        entries.sort();
        entries.into_iter().find_map(Self::open)
    }

    #[inline]
    fn len(&self) -> usize {
        self.data.len() / 16
    }

    #[inline]
    fn key(&self, i: usize) -> u64 {
        let off = i * 16;
        u64::from_be_bytes(self.data[off..off + 8].try_into().unwrap())
    }

    #[inline]
    fn raw_move(&self, i: usize) -> u16 {
        let off = i * 16 + 8;
        u16::from_be_bytes([self.data[off], self.data[off + 1]])
    }

    #[inline]
    fn weight(&self, i: usize) -> u16 {
        let off = i * 16 + 10;
        u16::from_be_bytes([self.data[off], self.data[off + 1]])
    }

    pub fn lookup(&self, pos: &Chess, rng: &mut u64) -> Option<Move> {
        let count = self.len();
        if count == 0 {
            return None;
        }
        let key = pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0;

        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.key(mid) < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo >= count || self.key(lo) != key {
            return None;
        }

        let mut candidates: Vec<(Move, u64)> = Vec::new();
        let mut total: u64 = 0;
        let mut i = lo;
        while i < count && self.key(i) == key {
            let w = self.weight(i) as u64;
            if w > 0 {
                if let Some(mv) = decode_move(self.raw_move(i), pos) {
                    candidates.push((mv, w));
                    total += w;
                }
            }
            i += 1;
        }
        if total == 0 {
            return None;
        }

        let mut pick = next_random(rng) % total;
        for (mv, w) in candidates {
            if pick < w {
                return Some(mv);
            }
            pick -= w;
        }
        None
    }
}

fn decode_move(raw: u16, pos: &Chess) -> Option<Move> {
    let to = Square::new((raw & 0x3f) as u32);
    let from = Square::new(((raw >> 6) & 0x3f) as u32);
    let promotion = match (raw >> 12) & 0x7 {
        0 => None,
        1 => Some(Role::Knight),
        2 => Some(Role::Bishop),
        3 => Some(Role::Rook),
        4 => Some(Role::Queen),
        _ => return None,
    };
    UciMove::Normal {
        from,
        to,
        promotion,
    }
    .to_move(pos)
    .ok()
}

fn next_random(state: &mut u64) -> u64 {
    if *state == 0 {
        *state = 0x9e37_79b9_7f4a_7c15;
    }
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}
