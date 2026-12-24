//! Query-local MaxScore for a live single-word union. Only live, date-matching
//! documents may establish a threshold; every skip is proved by an upward-rounded bound.
use super::{Posting, Source};
use crate::index::Dates;

struct Term<'a> {
    posting: Posting<'a>,
    weight: f64,
}
pub(super) fn scan(
    collector: &mut super::super::eval::Top,
    source: Source<'_>,
    postings: Vec<(Posting<'_>, u64)>,
    weights: &[f64],
    dates: Dates,
    ratio: f64,
) {
    let mut terms: Vec<_> = postings
        .into_iter()
        .zip(weights)
        .filter_map(|((posting, df), &weight)| (df != 0).then_some(Term { posting, weight }))
        .collect();
    terms.sort_unstable_by(|a, b| a.weight.total_cmp(&b.weight));
    let mut bounds = Vec::with_capacity(terms.len() + 1);
    bounds.push(0.0);
    for term in &terms {
        // BM25 saturation f/(f+norm) is strictly below one. Pad both the
        // individual weight and each addition to avoid an underestimate.
        let bound = (bounds.last().unwrap() + term.weight) * (1.0 + 1e-12);
        bounds.push(bound);
    }
    let mut pivot = 0;
    let meta = source.meta();
    loop {
        let floor = collector.floor();
        while pivot < terms.len() && bounds[pivot + 1] < floor {
            pivot += 1;
        }
        if pivot == terms.len() {
            break;
        }
        let doc = terms[pivot..]
            .iter()
            .map(|term| term.posting.doc())
            .min()
            .unwrap();
        if doc == u32::MAX {
            break;
        }
        let info = &meta[doc as usize];
        if info.dead || info.date < dates.from || info.date > dates.to {
            for term in &mut terms[pivot..] {
                if term.posting.doc() == doc {
                    term.posting.next();
                }
            }
            continue;
        }
        let norm = 0.9 * (0.6 + 0.4 * source.len(doc) as f64 * ratio);
        let mut score = 0.0;
        for term in &mut terms[pivot..] {
            if term.posting.doc() == doc {
                let f = term.posting.freq() as f64;
                score += term.weight * f / (f + norm);
                term.posting.next();
            }
        }
        let mut competitive = true;
        for i in (0..pivot).rev() {
            if (score + bounds[i + 1]) * (1.0 + 1e-12) < floor {
                competitive = false;
                break;
            }
            let term = &mut terms[i];
            term.posting.advance(doc);
            if term.posting.doc() == doc {
                let f = term.posting.freq() as f64;
                score += term.weight * f / (f + norm);
            }
        }
        if competitive {
            collector.push(doc, score);
        }
    }
}
