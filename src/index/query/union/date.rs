//! A query-local eligible-document driver for dense, narrowly date-filtered unions.
//! Metadata and postings remain in document order; dates need not be ordered.
use super::{Posting, Source};
use crate::index::Dates;

pub(super) fn scan(
    collector: &mut super::super::eval::Top,
    source: Source<'_>,
    postings: &mut [(Posting<'_>, u64)],
    weights: &[f64],
    dates: Dates,
    ratio: f64,
    occurrences: u64,
) -> bool {
    let meta = source.meta();
    // Do not pay an O(documents) planning pass for sparse postings or tiny
    // tails. Dates::ALL is deliberately excluded from this planner.
    if dates == Dates::ALL || meta.len() < 256 || occurrences < meta.len() as u64 / 2 {
        return false;
    }
    // Bound both allocation and the number of posting seeks. On a broad date
    // range, bail out without touching any posting iterator.
    let limit = (meta.len() / 16).min(256);
    let mut eligible = Vec::new();
    for (doc, info) in meta.iter().enumerate() {
        if !info.dead && info.len != 0 && info.date >= dates.from && info.date <= dates.to {
            if eligible.len() == limit {
                return false;
            }
            eligible.push(doc as u32);
        }
    }
    for doc in eligible {
        let norm = 0.9 * (0.6 + 0.4 * source.len(doc) as f64 * ratio);
        let mut score = 0.0;
        let mut matched = false;
        for ((posting, df), &weight) in postings.iter_mut().zip(weights) {
            if *df == 0 {
                continue;
            }
            posting.advance(doc);
            if posting.doc() == doc {
                let f = posting.freq() as f64;
                score += weight * f / (f + norm);
                matched = true;
            }
        }
        if matched {
            collector.push(doc, score);
        }
    }
    true
}
