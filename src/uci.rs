use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, EnPassantMode, Move, Position, zobrist::Zobrist128};

use crate::moves;
use crate::search::{INF, MATE_BOUND, MATE_SCORE, negamax};
use crate::tt::{self, TTBound, TTEntry, TranspositionTable, shakmaty_move_to_u16};

#[derive(Default, Clone, Copy)]
struct GoParams {
    depth: Option<u32>,
    movetime_ms: Option<u64>,
    wtime_ms: Option<u64>,
    btime_ms: Option<u64>,
    winc_ms: Option<u64>,
    binc_ms: Option<u64>,
    infinite: bool,
}

fn compute_budget(pos: &Chess, params: GoParams) -> Option<Duration> {
    if params.infinite {
        return None;
    }
    if let Some(ms) = params.movetime_ms {
        return Some(Duration::from_millis(ms.saturating_sub(10).max(1)));
    }
    let remaining = match pos.turn() {
        shakmaty::Color::White => params.wtime_ms,
        shakmaty::Color::Black => params.btime_ms,
    }?;
    let inc = match pos.turn() {
        shakmaty::Color::White => params.winc_ms.unwrap_or(0),
        shakmaty::Color::Black => params.binc_ms.unwrap_or(0),
    };

    let alloc = (remaining / 25) + (inc * 3 / 4);
    let safe = alloc.min(remaining.saturating_sub(25)).max(10);
    Some(Duration::from_millis(safe))
}

fn format_score(score: i32) -> String {
    if score.abs() >= MATE_SCORE - 256 {
        let plies = MATE_BOUND - score.abs();
        let mate_in = ((plies + 1) / 2).max(1);
        if score > 0 {
            format!("mate {mate_in}")
        } else {
            format!("mate -{mate_in}")
        }
    } else {
        format!("cp {score}")
    }
}

fn search_root(
    pos: Chess,
    params: GoParams,
    stop: &Arc<AtomicBool>,
    tt: &TranspositionTable,
) -> (Option<Move>, i32, u32, u64) {
    let legal_moves = pos.legal_moves();
    if legal_moves.is_empty() {
        return (None, 0, 0, 0);
    }

    let start = Instant::now();
    let deadline = compute_budget(&pos, params).map(|d| start + d);
    let max_depth = params.depth.unwrap_or(64);

    let mut best_move: Option<Move> = legal_moves.first().cloned();
    let mut best_score: i32 = -INF;
    let mut total_nodes: u64 = 0;
    let mut completed_depth: u32 = 0;

    let pos_hash = pos.zobrist_hash::<Zobrist128>(EnPassantMode::Legal).0;

    let legal_moves = pos.legal_moves();

    'depth_loop: for depth in 1..=max_depth {
        if stop.load(Ordering::Relaxed) || deadline.is_some_and(|dl| Instant::now() >= dl) {
            break;
        }

        if let Some(existing_deadline) = deadline {
            let stop_copy = stop.clone();
            std::thread::spawn(move || {
                loop {
                    std::thread::yield_now();

                    if std::time::Instant::now() >= existing_deadline {
                        stop_copy.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            });
        }

        let mut ordered_moves = legal_moves.clone();
        let tt_data = tt::probe_tt(tt, pos_hash);

        let tt_move: Option<Move>;

        match tt_data {
            None => tt_move = None,
            Some(entry) => {
                tt_move = tt::get_move_from_u16(&pos, entry.best_move, &legal_moves);
            }
        }
        moves::order_moves(&mut ordered_moves, tt_move);

        let mut iter_best_move: Option<Move> = None;
        let mut iter_best_score = -INF;
        let mut alpha = -INF;
        let beta = INF;
        let mut iter_nodes: u64 = 0;
        let mut stopped: bool = false;

        for mv in ordered_moves {
            if stop.load(Ordering::Relaxed) || deadline.is_some_and(|dl| Instant::now() >= dl) {
                break 'depth_loop;
            }

            let mut next_pos = pos.clone();
            next_pos.play_unchecked(mv);

            let score = -negamax(
                -beta,
                -alpha,
                depth.saturating_sub(1u32),
                next_pos,
                1,
                &mut iter_nodes,
                stop,
                &mut stopped,
                tt,
            );

            if stop.load(Ordering::Relaxed) {
                break 'depth_loop;
            }

            if score > iter_best_score {
                iter_best_score = score;
                iter_best_move = Some(mv.clone());
            }
            if score > alpha {
                alpha = score;
            }
        }

        total_nodes = total_nodes.saturating_add(iter_nodes);
        if let Some(mv) = iter_best_move {
            best_move = Some(mv.clone());
            best_score = iter_best_score;
            completed_depth = depth;

            let root_hash: u128 = pos.zobrist_hash::<Zobrist128>(EnPassantMode::Legal).into();
            tt::store_tt(
                tt,
                root_hash,
                TTEntry {
                    score: best_score as i16,
                    best_move: shakmaty_move_to_u16(mv.clone()).get(),
                    depth: depth as u8,
                    zobrist_data: 0,
                    bound: TTBound::Exact,
                },
            );

            let pv = tt::pv_from_tt(tt, &pos, depth as usize);
            let pv_str = pv
                .iter()
                .map(|m| m.to_uci(CastlingMode::Standard).to_string())
                .collect::<Vec<_>>()
                .join(" ");

            let elapsed_ms = start.elapsed().as_millis().max(1);
            let nps = (total_nodes as u128 * 1000) / elapsed_ms;
            println!(
                "info depth {depth} score {} nodes {total_nodes} nps {nps} time {elapsed_ms} pv {pv_str}",
                format_score(best_score)
            );
        }

        if best_score.abs() >= MATE_SCORE - (depth as i32) && params.depth.is_none() {
            break;
        }
    }

    (best_move, best_score, completed_depth, total_nodes)
}

fn parse_position(line: &str) -> Result<Chess, String> {
    let mut tokens = line.split_whitespace().skip(1);
    let mut pos = match tokens.next() {
        Some("startpos") => Chess::default(),
        Some("fen") => {
            let fen_parts: Vec<&str> = tokens.by_ref().take_while(|&t| t != "moves").collect();
            let fen_str = fen_parts.join(" ");
            let fen: Fen = fen_str.parse().map_err(|e| format!("invalid FEN: {e}"))?;
            fen.into_position(CastlingMode::Standard)
                .map_err(|e| format!("illegal FEN position: {e}"))?
        }
        _ => return Err("expected startpos or fen".into()),
    };

    if let Some(moves_idx) = line.find(" moves ") {
        for mv_str in line[moves_idx + 7..].split_whitespace() {
            let uci: UciMove = mv_str
                .parse()
                .map_err(|e| format!("bad UCI move {mv_str}: {e}"))?;
            let mv = uci
                .to_move(&pos)
                .map_err(|e| format!("illegal move {mv_str}: {e}"))?;
            pos.play_unchecked(mv);
        }
    }

    Ok(pos)
}

fn parse_go(line: &str) -> GoParams {
    let mut params = GoParams::default();
    let mut tokens = line.split_whitespace().skip(1);

    while let Some(tok) = tokens.next() {
        match tok {
            "depth" => params.depth = tokens.next().and_then(|v| v.parse().ok()),
            "movetime" => params.movetime_ms = tokens.next().and_then(|v| v.parse().ok()),
            "wtime" => params.wtime_ms = tokens.next().and_then(|v| v.parse().ok()),
            "btime" => params.btime_ms = tokens.next().and_then(|v| v.parse().ok()),
            "winc" => params.winc_ms = tokens.next().and_then(|v| v.parse().ok()),
            "binc" => params.binc_ms = tokens.next().and_then(|v| v.parse().ok()),
            "infinite" => params.infinite = true,
            _ => {}
        }
    }
    params
}

pub fn uci_loop() {
    let stdin = io::stdin();
    let mut pos = Chess::default();

    let mut search_handle: Option<JoinHandle<()>> = None;
    let mut search_stop = Arc::new(AtomicBool::new(true));
    let mut tt = tt::new_tt((16 * 1024 * 1024) / std::mem::size_of::<AtomicU64>());

    let stop_current_search = |handle: &mut Option<JoinHandle<()>>, stop: &Arc<AtomicBool>| {
        stop.store(true, Ordering::Relaxed);
        if let Some(h) = handle.take() {
            let _ = h.join();
        }
    };

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        if line == "uci" {
            println!("id name ShakmatyNegamax");
            println!("id author You");
            println!("option name Hash type spin default 16 min 1 max 1024");
            println!("uciok");
        } else if line == "isready" {
            println!("readyok");
        } else if line == "ucinewgame" {
            stop_current_search(&mut search_handle, &search_stop);
            pos = Chess::default();
            tt::clear_tt(&tt);
        } else if line.starts_with("setoption ") {
            stop_current_search(&mut search_handle, &search_stop);
            let mut tokens = line.split_whitespace().skip(1);
            if let (Some("name"), Some(name), Some("value"), Some(value)) =
                (tokens.next(), tokens.next(), tokens.next(), tokens.next())
            {
                if name.eq_ignore_ascii_case("hash") {
                    if let Ok(mb) = value.parse::<usize>() {
                        let bytes = mb.max(1) * 1024 * 1024;
                        let entries = bytes / std::mem::size_of::<AtomicU64>();
                        tt = tt::new_tt(entries);
                    }
                }
            }
        } else if line.starts_with("position ") {
            stop_current_search(&mut search_handle, &search_stop);
            match parse_position(line) {
                Ok(new_pos) => pos = new_pos,
                Err(err) => eprintln!("info string {err}"),
            }
        } else if line == "go" || line.starts_with("go ") {
            stop_current_search(&mut search_handle, &search_stop);

            let params = parse_go(line);
            let search_pos = pos.clone();
            let stop_flag = Arc::new(AtomicBool::new(false));
            search_stop = Arc::clone(&stop_flag);
            let search_tt = Arc::clone(&tt);

            search_handle = Some(thread::spawn(move || {
                let (best_move, _score, _depth, _nodes) =
                    search_root(search_pos, params, &stop_flag, &search_tt);
                match best_move {
                    Some(mv) => println!("bestmove {}", mv.to_uci(CastlingMode::Standard)),
                    None => println!("bestmove 0000"),
                }
            }));
        } else if line == "stop" {
            stop_current_search(&mut search_handle, &search_stop);
        } else if line == "quit" {
            stop_current_search(&mut search_handle, &search_stop);
            break;
        }

        let _ = io::stdout().flush();
    }
}
