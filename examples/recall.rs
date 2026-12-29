//! What a search shows for each question of a benchmark, each history in a memory of its own.
//! `bench/README.md` says how the files are made and what is done with the result.
//!
//!     cargo run --release --example recall -- HISTORIES MODEL PICKS ROOMS [THREADS]
//!
//! A line of HISTORIES is one history: {"history", "turns": [{"id", "session", "role", "text"}],
//! "questions": [{"id", "query", "evidence": [turn ids]}]}, its turns in the order they were said.
//! MODEL is the folder of an embedding model and ROOMS a list such as 4000,16000. A line of PICKS
//! is one question: for each room the turns shown, each with its excerpt if it is not shown whole,
//! and how many of its evidence turns are shown whole and in part.

use distill::{Embedder, History, Role, Search, Turn};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::sync::Mutex;

#[derive(Deserialize)]
struct Told {
    history: String,
    turns: Vec<Said>,
    questions: Vec<Question>,
}

#[derive(Deserialize)]
struct Said {
    id: String,
    session: String,
    role: Role,
    text: String,
}

#[derive(Deserialize)]
struct Question {
    id: String,
    query: String,
    evidence: Vec<String>,
}

/// Shown counts, for one room, the questions with evidence and those that had all of it shown.
#[derive(Default)]
struct Shown {
    questions: usize,
    whole: usize,
    whole_or_part: usize,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut arg = |what: &str| args.next().unwrap_or_else(|| panic!("give {what}"));
    let histories = std::fs::File::open(arg("the file of histories")).unwrap();
    let embedder = Embedder::open(arg("the model's folder")).unwrap();
    let picks = std::fs::File::create(arg("the file to write")).unwrap();
    let rooms = arg("the rooms, such as 4000,16000");
    let rooms: Vec<usize> = rooms.split(',').map(|room| room.parse().unwrap()).collect();
    let cores = std::thread::available_parallelism().unwrap().get();
    let threads = args.next().map_or(cores, |n| n.parse().unwrap());

    let lines = Mutex::new(BufReader::new(histories).lines());
    let picks = Mutex::new(picks);
    let shown: Mutex<BTreeMap<usize, Shown>> = Mutex::new(BTreeMap::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let Some(line) = lines.lock().unwrap().next() else {
                    break;
                };
                let told: Told = serde_json::from_str(&line.unwrap()).unwrap();
                let started = std::time::Instant::now();
                let written = search(&told, &embedder, &rooms, &shown);
                picks.lock().unwrap().write_all(written.as_bytes()).unwrap();
                let (turns, took) = (told.turns.len(), started.elapsed());
                eprintln!("{}: {turns} turns, {took:.0?}", told.history);
            });
        }
    });
    for (room, shown) in shown.into_inner().unwrap() {
        println!(
            "room {room}: of {} questions with evidence, all of it is shown whole for {} and whole or in part for {}",
            shown.questions, shown.whole, shown.whole_or_part
        );
    }
}

/// Search keeps one history and gives the lines of PICKS for its questions.
fn search(
    told: &Told,
    embedder: &Embedder,
    rooms: &[usize],
    shown: &Mutex<BTreeMap<usize, Shown>>,
) -> String {
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    let mut embed = |texts: &[&str]| embedder.vectors(texts);
    let turn = |(at, said): (usize, &Said)| {
        Turn::said(&said.id, &said.session, said.role, at as i64, &said.text)
    };
    let turns: Vec<Turn> = told.turns.iter().enumerate().map(turn).collect();
    history.store(&turns, &mut embed).unwrap();
    let whole: HashMap<&str, &str> = told
        .turns
        .iter()
        .map(|said| (said.id.as_str(), said.text.as_str()))
        .collect();
    let mut lines = String::new();
    for question in &told.questions {
        let evidence: HashSet<&str> = question
            .evidence
            .iter()
            .map(String::as_str)
            .filter(|id| whole.contains_key(id))
            .collect();
        let mut by_room = BTreeMap::new();
        for &room in rooms {
            let search = Search {
                query: &question.query,
                since_ms: None,
                until_ms: None,
                except: None,
                hits: usize::MAX,
                room,
            };
            let found = history.search(&search, &mut embed, None).unwrap();
            let (mut full, mut part) = (0, 0);
            let mut picked = Vec::new();
            for hit in &found {
                let is_whole = whole[hit.id.as_str()] == hit.text;
                if evidence.contains(hit.id.as_str()) {
                    full += is_whole as usize;
                    part += !is_whole as usize;
                }
                picked.push(serde_json::json!([
                    hit.id,
                    (!is_whole).then_some(&hit.text)
                ]));
            }
            if !evidence.is_empty() {
                let mut shown = shown.lock().unwrap();
                let shown = shown.entry(room).or_default();
                shown.questions += 1;
                shown.whole += (full == evidence.len()) as usize;
                shown.whole_or_part += (full + part == evidence.len()) as usize;
            }
            by_room.insert(
                room.to_string(),
                serde_json::json!({"picked": picked, "evidence": evidence.len(), "whole": full, "part": part}),
            );
        }
        let line =
            serde_json::json!({"history": told.history, "id": question.id, "rooms": by_room});
        lines.push_str(&line.to_string());
        lines.push('\n');
    }
    lines
}
