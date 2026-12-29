pub mod search;
pub mod eval;
pub mod moves;
pub mod qsearch;
pub mod uci;
pub mod tt;

fn main() {
    println!("Chess Today 0.1 by Quickestx\nWarning: You will beat it easily. It is not strong.\nFeatures: MVV-LVA, TT, Tapered PeSTO evaluation, LMR, Quiescence");
    uci::uci_loop();
}