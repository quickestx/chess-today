use arrayvec::ArrayVec;

pub type RepHistory = ArrayVec<u128, 4096>;

#[inline]
pub fn is_repetition(history: &RepHistory, pos_hash: u128, halfmoves: u32, root_len: usize) -> bool {
    let fmr = halfmoves as usize;
    let len = history.len();
    let start = len.saturating_sub(fmr);
    let mut seen_before_root = 0;

    let mut i = len.saturating_sub(2);
    while i >= start {
        if history[i] == pos_hash {
            if i >= root_len {
                return true;
            }
            seen_before_root += 1;
            if seen_before_root >= 2 {
                return true;
            }
        }
        if i < 2 {
            break;
        }
        i -= 2;
    }
    false
}
