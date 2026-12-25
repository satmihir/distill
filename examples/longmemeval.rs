//! Measures search on LongMemEval: how often all evidence for a question is among the best turns
//! that fit a budget of tokens. It needs `longmemeval_s_cleaned.json` from
//! https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned. With the folder of an embedding
//! model it searches by meaning too, and takes hours to embed the turns.
//!
//!     cargo run --release --example longmemeval -- FILE [MODEL]

use distill::{Embedder, History, Role, Search, Turn};
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const BUDGETS: [usize; 5] = [1_000, 2_000, 4_000, 8_000, 16_000];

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

/// Outcome is the least budget that holds all evidence, and how long the search took.
struct Outcome {
    kind: String,
    needed: usize,
    took: Duration,
}

fn main() {
    let path = std::env::args().nth(1).expect("name the dataset's file");
    let questions: Vec<Question> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = std::env::args().nth(2);
    let embedder = model.map(|dir| Embedder::open(dir).unwrap());
    let threads = std::thread::available_parallelism().unwrap().get();
    let next = AtomicUsize::new(0);
    let outcomes = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(question) = questions.get(next.fetch_add(1, Ordering::Relaxed)) {
                    outcomes
                        .lock()
                        .unwrap()
                        .extend(ask(question, embedder.as_ref()));
                }
            });
        }
    });
    report(outcomes.into_inner().unwrap());
}

/// Ask is None for a question without evidence, whose right answer is that there is none.
fn ask(question: &Question, embedder: Option<&Embedder>) -> Option<Outcome> {
    let mut turns = Vec::new();
    let mut evidence = HashSet::new();
    for (s, session) in question.haystack_sessions.iter().enumerate() {
        for said in session {
            let id = turns.len().to_string();
            if said.has_answer {
                evidence.insert(id.clone());
            }
            turns.push(Turn {
                id,
                session: s.to_string(),
                role: said.role,
                at_ms: 0,
                text: said.content.clone(),
            });
        }
    }
    if evidence.is_empty() || question.question_id.ends_with("_abs") {
        return None;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    history.add(&turns).unwrap();
    for turn in &turns {
        if let Some(embedder) = embedder {
            history
                .embed(&turn.id, &embedder.vector(&turn.text))
                .unwrap();
        }
    }
    let start = Instant::now();
    let meaning = embedder.map(|embedder| embedder.vector(&question.question));
    let found = history
        .search(&Search {
            query: &question.question,
            meaning: meaning.as_ref(),
            since_ms: None,
            until_ms: None,
            except: None,
            limit: usize::MAX,
        })
        .unwrap();
    let took = start.elapsed();
    let budgets = BUDGETS.iter().copied();
    let fits = |budget: &usize| {
        let mut left = *budget;
        let mut missing = evidence.clone();
        for found in &found {
            let tokens = found.turn.text.chars().count().div_ceil(4);
            if tokens <= left {
                left -= tokens;
                missing.remove(&found.turn.id);
            }
        }
        missing.is_empty()
    };
    Some(Outcome {
        kind: question.question_type.clone(),
        needed: budgets.clone().find(fits).unwrap_or(usize::MAX),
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
        "{:28}{:>5}  share with all evidence within {BUDGETS:?} tokens",
        "", "n"
    );
    for (kind, needed) in kinds {
        let share = |budget: usize| {
            100.0 * needed.iter().filter(|n| **n <= budget).count() as f64 / needed.len() as f64
        };
        let shares = BUDGETS.map(share);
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
