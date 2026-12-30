pub mod search;
pub mod eval;
pub mod moves;
pub mod qsearch;
pub mod uci;
pub mod tt;
pub mod book;
pub mod repetition;

fn main() {
    println!("Chess Today {} by Quickestx\nWarning: You will beat it easily. It is not strong.\nFeatures: MVV-LVA, TT, Tapered PeSTO evaluation, LMR, Quiescence, Repetition Detection", env!("CARGO_PKG_VERSION"));
    uci::uci_loop();
}