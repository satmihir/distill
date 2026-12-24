//! Segment-at-a-time evaluation: rare conjunction anchors, streaming positions,
//! global live document frequencies, and only k retained document references.
use super::parse::{Clause, Query};
use super::posting::{Posting, Source};
use super::Sign;
use crate::index::View;
use crate::index::{Dates, Found, Result};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

fn sources(view: View<'_>) -> impl Iterator<Item = Source<'_>> {
    view.segments
        .iter()
        .map(Source::Disk)
        .chain(std::iter::once(Source::Mem(view.mem)))
}

pub(super) fn weights(view: View<'_>, query: &Query) -> Vec<f64> {
    let idfs: Vec<_> = query
        .words
        .iter()
        .zip(&query.positive)
        .map(|(word, &positive)| {
            if !positive {
                return 0.0;
            }
            let df: u64 = sources(view).map(|s| s.live_df(word)).sum();
            (1.0 + (view.nonempty as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln()
        })
        .collect();
    query
        .clauses
        .iter()
        .map(|c| c.words.iter().map(|&w| idfs[w]).sum())
        .collect()
}

/// Each word occurrence has an independent position iterator, including repeats.
/// Only iterator state (not decoded position lists) is held for a document.
fn frequency(
    clause: &Clause,
    anchor: usize,
    postings: &mut [Posting<'_>],
    doc: u32,
    all: bool,
) -> u32 {
    for &word in &clause.words {
        postings[word].advance(doc);
        if postings[word].doc() != doc {
            return 0;
        }
    }
    if clause.words.len() == 1 {
        return if all {
            postings[clause.words[0]].freq()
        } else {
            1
        };
    }
    let mut positions: Vec<_> = clause
        .words
        .iter()
        .map(|&w| postings[w].positions().peekable())
        .collect();
    let mut count = 0;
    while let Some(position) = positions[anchor].next() {
        let Some(base) = (position as usize).checked_sub(anchor) else {
            continue;
        };
        let mut matched = true;
        for (offset, stream) in positions.iter_mut().enumerate() {
            if offset == anchor {
                continue;
            }
            let Some(target) = base.checked_add(offset).and_then(|p| u32::try_from(p).ok()) else {
                return count;
            };
            while stream.peek().is_some_and(|&p| p < target) {
                stream.next();
            }
            match stream.peek() {
                None => return count,
                Some(&p) if p == target => (),
                _ => matched = false,
            }
        }
        if matched {
            count += 1;
            if !all {
                return count;
            }
        }
    }
    count
}

fn scan(
    mut visit: impl FnMut(u32, f64),
    source: Source<'_>,
    query: &Query,
    dates: Dates,
    weights: Option<&[f64]>,
    ratio: f64,
) {
    let (mut postings, dfs): (Vec<_>, Vec<_>) =
        query.words.iter().map(|w| source.posting(w)).unzip();
    let anchors: Vec<_> = query
        .clauses
        .iter()
        .map(|c| {
            c.words
                .iter()
                .enumerate()
                .min_by_key(|(_, w)| dfs[**w])
                .unwrap()
                .0
        })
        .collect();
    let mut required: Vec<_> = query
        .clauses
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (c.sign == Sign::Required).then_some(i))
        .collect();
    required.sort_unstable_by_key(|&i| dfs[query.clauses[i].words[anchors[i]]]);
    let excluded: Vec<_> = query
        .clauses
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (c.sign == Sign::Excluded).then_some(i))
        .collect();
    let optional: Vec<_> = query
        .clauses
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (c.sign == Sign::Optional).then_some(i))
        .collect();
    let conjunction = !required.is_empty();
    let mut drivers: Vec<_> = if conjunction {
        required
            .iter()
            .flat_map(|&i| query.clauses[i].words.iter().copied())
            .collect()
    } else {
        optional
            .iter()
            .map(|&i| query.clauses[i].words[anchors[i]])
            .collect()
    };
    drivers.sort_unstable();
    drivers.dedup();
    drivers.sort_unstable_by_key(|&w| dfs[w]);
    if drivers.is_empty() {
        return;
    }
    let meta = source.meta();
    loop {
        let doc = if conjunction {
            let mut doc = postings[drivers[0]].doc();
            loop {
                let mut same = true;
                for &w in &drivers {
                    postings[w].advance(doc);
                    if postings[w].doc() > doc {
                        doc = postings[w].doc();
                        same = false;
                    }
                }
                if same || doc == u32::MAX {
                    break;
                }
            }
            doc
        } else {
            drivers.iter().map(|&w| postings[w].doc()).min().unwrap()
        };
        if doc == u32::MAX {
            break;
        }
        let info = &meta[doc as usize];
        if !info.dead && info.date >= dates.from && info.date <= dates.to {
            let score_all = weights.is_some();
            let mut matched = true;
            let mut score = 0.0;
            let norm = if score_all {
                0.9 * (0.6 + 0.4 * source.len(doc) as f64 * ratio)
            } else {
                0.0
            };
            for &i in &required {
                let f = frequency(&query.clauses[i], anchors[i], &mut postings, doc, score_all);
                if f == 0 {
                    matched = false;
                    break;
                }
                if let Some(weights) = weights {
                    score += weights[i] * f as f64 / (f as f64 + norm);
                }
            }
            if matched {
                for &i in &excluded {
                    if frequency(&query.clauses[i], anchors[i], &mut postings, doc, false) != 0 {
                        matched = false;
                        break;
                    }
                }
            }
            if matched {
                let mut any = conjunction;
                // Optional clauses do not affect membership when there are required clauses.
                if score_all || !conjunction {
                    for &i in &optional {
                        let f =
                            frequency(&query.clauses[i], anchors[i], &mut postings, doc, score_all);
                        if f != 0 {
                            any = true;
                            if let Some(weights) = weights {
                                score += weights[i] * f as f64 / (f as f64 + norm);
                            } else {
                                break;
                            }
                        }
                    }
                }
                if any {
                    visit(doc, score);
                }
            }
        }
        // All driver cursors are monotonic. Other clause tests may already have
        // advanced a driver beyond this candidate, in which case leave it alone.
        if conjunction {
            postings[drivers[0]].next();
        } else {
            for &w in &drivers {
                if postings[w].doc() == doc {
                    postings[w].next();
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Ranked {
    source: usize,
    doc: u32,
    score: f64,
}
impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.source.cmp(&other.source))
            .then_with(|| self.doc.cmp(&other.doc))
    }
}

/// One competitive set for the entire query. Only eligible live/date matches
/// are offered by evaluators, so its floor is safe for every remaining source.
pub(super) struct Top {
    heap: BinaryHeap<Ranked>,
    k: usize,
    source: usize,
}
impl Top {
    pub(super) fn floor(&self) -> f64 {
        if self.k != 0 && self.heap.len() == self.k {
            self.heap.peek().unwrap().score
        } else {
            0.0
        }
    }
    pub(super) fn push(&mut self, doc: u32, score: f64) {
        if self.k == 0 {
            return;
        }
        let hit = Ranked {
            source: self.source,
            doc,
            score,
        };
        if self.heap.len() < self.k {
            self.heap.push(hit);
        } else if score > self.heap.peek().unwrap().score {
            *self.heap.peek_mut().unwrap() = hit;
        }
    }
}

#[path = "mixed.rs"]
mod mixed;

pub(super) fn top(view: View<'_>, query: &Query, k: usize, dates: Dates) -> Result<Vec<Found>> {
    if k == 0 || dates.from > dates.to || view.nonempty == 0 || !query.has_positive() {
        return Ok(Vec::new());
    }
    let weights = weights(view, query);
    let union_weights = super::union::weights(query, &weights);
    let mixed = k <= 64 && mixed::supports(query);
    let ratio = view.nonempty as f64 / view.stats.words as f64;
    let mut collector = Top {
        heap: BinaryHeap::new(),
        k,
        source: 0,
    };
    for (source_id, source) in sources(view).enumerate() {
        collector.source = source_id;
        if mixed {
            mixed::scan(&mut collector, source, query, &weights, dates, ratio);
            continue;
        }
        if let Some(words) = &union_weights {
            if super::union::scan(&mut collector, source, query, words, dates, ratio, k) {
                continue;
            }
        }
        scan(
            |doc, score| collector.push(doc, score),
            source,
            query,
            dates,
            Some(&weights),
            ratio,
        );
    }
    collector
        .heap
        .into_sorted_vec()
        .into_iter()
        .map(|hit| {
            let (id, date) = if let Some(segment) = view.segments.get(hit.source) {
                (
                    segment.reader.id(hit.doc)?,
                    segment.meta[hit.doc as usize].date,
                )
            } else {
                let id = view
                    .mem
                    .ids
                    .get(hit.doc as usize)
                    .ok_or_else(|| crate::index::Error::Index("missing mutable id".into()))?;
                (id.clone(), view.mem.meta[hit.doc as usize].date)
            };
            Ok(Found {
                id,
                score: hit.score as f32,
                date,
            })
        })
        .collect()
}
