//! Incrementally built inverted lists and BM25 scoring.

use std::collections::{HashMap, HashSet};

use super::terms;

#[derive(Default)]
struct Term {
    postings: Vec<(u32, u32)>,
}

/// A passage-ordered inverted index with query-time BM25 statistics.
#[derive(Default)]
pub(crate) struct Postings {
    ids: HashMap<String, usize>,
    terms: Vec<Term>,
    lengths: Vec<u32>,
    total_length: u64,
}

impl Postings {
    /// Appends a passage to the index.
    pub(crate) fn add(&mut self, text: &str) {
        let doc = u32::try_from(self.lengths.len()).expect("too many passages");
        let mut counts: HashMap<usize, u32> = HashMap::new();
        let mut length = 0u32;
        terms::each(text, |word| {
            let id = match self.ids.get(word) {
                Some(&id) => id,
                None => {
                    let id = self.terms.len();
                    self.ids.insert(word.to_owned(), id);
                    self.terms.push(Term::default());
                    id
                }
            };
            let count = counts.entry(id).or_default();
            *count = count.saturating_add(1);
            length = length.saturating_add(1);
        });
        for (id, count) in counts {
            self.terms[id].postings.push((doc, count));
        }
        self.lengths.push(length);
        self.total_length += u64::from(length);
    }

    /// Scores every passage in insertion order, normalized to the query's BM25 upper bound.
    pub(crate) fn scores(&self, query: &str) -> Vec<f32> {
        let mut scores = vec![0.0f64; self.lengths.len()];
        if self.lengths.is_empty() {
            return Vec::new();
        }
        let mut seen = HashSet::new();
        let mut ids = Vec::new();
        terms::each(query, |word| {
            if let Some(&id) = self.ids.get(word) {
                if seen.insert(id) {
                    ids.push(id);
                }
            }
        });
        let n = self.lengths.len() as f64;
        let average = self.total_length as f64 / n;
        let mut upper = 0.0;
        for id in ids {
            let list = &self.terms[id].postings;
            let df = list.len() as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            upper += idf * 2.2;
            for &(doc, count) in list {
                let tf = f64::from(count);
                let norm = 0.25 + 0.75 * f64::from(self.lengths[doc as usize]) / average;
                scores[doc as usize] += idf * (tf * 2.2) / (tf + 1.2 * norm);
            }
        }
        if upper == 0.0 {
            return vec![0.0; self.lengths.len()];
        }
        scores
            .into_iter()
            .map(|score| (score / upper).clamp(0.0, 1.0) as f32)
            .collect()
    }
}
