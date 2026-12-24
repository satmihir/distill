use crate::candidates::{Candidate, Effect, Kind};
use std::collections::HashSet;

/// PIN is the probability from which a fact is worth telling every chat.
pub const PIN: f64 = 0.75;

const DAY_MS: i64 = 24 * 60 * 60 * 1000;

/// Score is how likely a fact is worth telling every chat, and what made it so.
#[derive(Clone, Debug, PartialEq)]
pub struct Score {
    pub probability: f64,
    pub reasons: Vec<String>,
}

/// Scorer judges a candidate by its evidence alone: it reads no store and calls no model, so
/// that a new one can be tried on all evidence so far before it decides anything.
pub trait Scorer {
    fn score(&self, candidate: &Candidate, now_ms: i64) -> Score;
}

/// Weighted asks two questions, each in log-odds that evidence adds to or takes from: is the
/// fact true and lasting, and does every chat need it? The weights are set by hand.
pub struct Weighted;

impl Scorer for Weighted {
    fn score(&self, candidate: &Candidate, now_ms: i64) -> Score {
        let (mut lasting, mut needed) = match candidate.kind {
            // Costly to get wrong, so once is enough.
            Kind::Safety => (2.0, 3.0),
            Kind::Answers => (0.5, 1.0),
            Kind::Person => (0.0, 0.0),
            Kind::Work => (0.0, -0.5),
            // A search finds these when a chat is about them.
            Kind::Taste => (0.0, -3.0),
            Kind::Passing => (-2.0, -2.0),
        };
        let support = Support::of(candidate);
        lasting += 1.5 * (support.days.max(1) as f64).ln();
        lasting += 0.3 * (1.0 + support.span_days).ln();
        lasting -= 3.0 * support.contradictions as f64;
        let age = (now_ms - support.last_ms) as f64 / DAY_MS as f64;
        if age > 180.0 {
            lasting -= (age / 180.0).ln();
        }
        needed += 1.6 * (1.0 + support.helped as f64).ln();
        let (lasting, needed) = (sigmoid(lasting), sigmoid(needed));
        Score {
            probability: lasting * needed,
            reasons: vec![
                format!(
                    "said on {} days over {:.0}",
                    support.days, support.span_days
                ),
                format!("contradicted {} times since", support.contradictions),
                format!(
                    "would have helped {} chats that did not mention it",
                    support.helped
                ),
                format!("lasting {lasting:.2}, needed {needed:.2}"),
            ],
        }
    }
}

/// Repetition counts only the days a fact was said on. It is the baseline to beat.
pub struct Repetition;

impl Scorer for Repetition {
    fn score(&self, candidate: &Candidate, _now_ms: i64) -> Score {
        let days = Support::of(candidate).days;
        Score {
            probability: days as f64 / (days as f64 + 1.0),
            reasons: vec![format!("said on {days} days")],
        }
    }
}

struct Support {
    days: usize,
    span_days: f64,
    last_ms: i64,
    /// contradictions counts the ones after the fact was last supported.
    contradictions: usize,
    /// helped counts chats, as one chat needs a fact only once.
    helped: usize,
}

impl Support {
    fn of(candidate: &Candidate) -> Support {
        let events = |effect: Effect| candidate.events.iter().filter(move |e| e.effect == effect);
        let times = || events(Effect::Supports).map(|e| e.at_ms);
        let days: HashSet<i64> = times().map(|at| at.div_euclid(DAY_MS)).collect();
        let last_ms = times().max().unwrap_or(0);
        let chats: HashSet<&str> = events(Effect::Helps).map(|e| e.session.as_str()).collect();
        Support {
            days: days.len(),
            span_days: (last_ms - times().min().unwrap_or(0)) as f64 / DAY_MS as f64,
            last_ms,
            contradictions: events(Effect::Contradicts)
                .filter(|e| e.at_ms > last_ms)
                .count(),
            helped: chats.len(),
        }
    }
}

fn sigmoid(log_odds: f64) -> f64 {
    1.0 / (1.0 + (-log_odds).exp())
}
