//! Measures search on LongMemEval: how often a search shows all evidence for a question whole
//! within a room of tokens. It needs `longmemeval_s_cleaned.json` from
//! https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned and the folder of an embedding
//! model, and takes hours to embed the turns.
//!
//!     cargo run --release --example longmemeval -- FILE MODEL

use distill::{Embedder, History, Role, Search, Turn};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const ROOMS: [usize; 5] = [1_000, 2_000, 4_000, 8_000, 16_000];

#[derive(Deserialize)]
struct Question {
    question_id: String,
    question_type: String,
    question: String,
    haystack_sessions: Vec<Vec<Said>>,
}

#[derive(Deserialize)]
struct Said {
    role: Role,
    content: String,
    #[serde(default)]
    has_answer: bool,
}

/// Outcome is the least room that showed all evidence, and how long a search took.
struct Outcome {
    kind: String,
    needed: usize,
    took: Duration,
}

fn main() {
    let path = std::env::args().nth(1).expect("name the dataset's file");
    let questions: Vec<Question> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = std::env::args().nth(2).expect("name the model's folder");
    let embedder = Embedder::open(model).unwrap();
    let threads = std::thread::available_parallelism().unwrap().get();
    let next = AtomicUsize::new(0);
    let outcomes = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(question) = questions.get(next.fetch_add(1, Ordering::Relaxed)) {
                    outcomes.lock().unwrap().extend(ask(question, &embedder));
                }
            });
        }
    });
    report(outcomes.into_inner().unwrap());
}

/// Ask is None for a question without evidence, whose right answer is that there is none.
fn ask(question: &Question, embedder: &Embedder) -> Option<Outcome> {
    let mut turns = Vec::new();
    let mut evidence = HashSet::new();
    for (s, session) in question.haystack_sessions.iter().enumerate() {
        for said in session {
            let id = turns.len().to_string();
            if said.has_answer {
                evidence.insert(id.clone());
            }
            turns.push(Turn::said(&id, &s.to_string(), said.role, 0, &said.content));
        }
    }
    if evidence.is_empty() || question.question_id.ends_with("_abs") {
        return None;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    let mut embed = |texts: &[&str]| embedder.vectors(texts);
    history.store(&turns, &mut embed).unwrap();
    let whole: HashMap<&str, String> = turns.iter().map(|t| (t.id.as_str(), t.text())).collect();
    let mut took = Duration::ZERO;
    let mut shows = |room: &usize| {
        let search = Search {
            query: &question.question,
            since_ms: None,
            until_ms: None,
            except: None,
            hits: usize::MAX,
            room: *room,
        };
        let start = Instant::now();
        let found = history.search(&search, &mut embed, None).unwrap();
        took = start.elapsed();
        let shown = found
            .iter()
            .filter(|found| whole[found.id.as_str()] == found.text);
        let shown: HashSet<&str> = shown.map(|found| found.id.as_str()).collect();
        evidence.iter().all(|id| shown.contains(id.as_str()))
    };
    let needed = ROOMS.iter().copied().find(|room| shows(room));
    Some(Outcome {
        kind: question.question_type.clone(),
        needed: needed.unwrap_or(usize::MAX),
        took,
    })
}

fn report(mut outcomes: Vec<Outcome>) {
    let mut kinds: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for outcome in &outcomes {
        kinds.entry(&outcome.kind).or_default().push(outcome.needed);
        kinds.entry("all").or_default().push(outcome.needed);
    }
    println!(
        "{:28}{:>5}  share with all evidence shown within {ROOMS:?} tokens",
        "", "n"
    );
    for (kind, needed) in kinds {
        let share = |room: usize| {
            100.0 * needed.iter().filter(|n| **n <= room).count() as f64 / needed.len() as f64
        };
        let shares = ROOMS.map(share);
        let row: String = shares.iter().map(|share| format!("{share:7.1}")).collect();
        let mean = shares.iter().sum::<f64>() / shares.len() as f64;
        println!("{kind:28}{:5}{row}  mean {mean:.1}", needed.len());
    }
    outcomes.sort_by_key(|outcome| outcome.took);
    println!(
        "search took {:?} at the median and {:?} at the 95th percentile",
        outcomes[outcomes.len() / 2].took,
        outcomes[outcomes.len() * 95 / 100].took
    );
}
