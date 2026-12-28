//! Passage-level lexical indexing.

mod postings;
mod terms;
#[cfg(test)]
mod word_tests;

use crate::history::Entry;
use postings::Postings;
pub(crate) use terms::stem;

/// A word index aligned with the flattened passages of a sequence of entries.
pub(crate) struct Index {
    postings: Postings,
    whole: Postings,
    lengths: Vec<usize>,
}

impl Index {
    /// Builds an index over the passages of the supplied rows.
    pub(crate) fn build(rows: &[Entry]) -> Self {
        let mut index = Self {
            postings: Postings::default(),
            whole: Postings::default(),
            lengths: Vec::new(),
        };
        index.extend(rows);
        index
    }

    /// Appends the passages of additional rows in row and passage order.
    pub(crate) fn extend(&mut self, rows: &[Entry]) {
        for row in rows {
            self.whole.add(&row.text);
            self.lengths.push(row.passages.len());
            for passage in &row.passages {
                self.postings.add(&row.text[passage.start..passage.end]);
            }
        }
    }

    /// Scores passages in flattened insertion order.
    pub(crate) fn scores(&self, query: &str) -> Vec<f32> {
        let mut pieces = self.postings.scores(query);
        let whole = self.whole.scores(query);
        let mut offset = 0;
        for (&length, score) in self.lengths.iter().zip(whole) {
            if length > 1 {
                // Whole-turn evidence connects query terms spread across different passages,
                // but cannot make a passage with no matching words appear to match.
                for piece in &mut pieces[offset..offset + length] {
                    if *piece > 0.0 {
                        *piece = 0.75 * *piece + 0.25 * score;
                    }
                }
            }
            offset += length;
        }
        pieces
    }
}

#[cfg(test)]
mod tests {
    use super::Index;
    use crate::history::{Entry, Form, Part, Passage, Role, Turn};

    fn entry(text: &str, spans: &[(usize, usize)]) -> Entry {
        Entry {
            turn: Turn {
                id: text.into(),
                session: "s".into(),
                role: Role::User,
                at_ms: 0,
                parts: vec![Part {
                    form: Form::Said,
                    text: text.into(),
                }],
            },
            text: text.into(),
            passages: spans
                .iter()
                .map(|&(start, end)| Passage {
                    start,
                    end,
                    form: Form::Said,
                    vector: Vec::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn whole_turn_context_preserves_no_overlap_and_single_passages() {
        let rows = vec![
            entry("apple pear plum", &[(0, 5), (6, 10), (11, 15)]),
            entry("apple", &[(0, 5)]),
        ];
        let index = Index::build(&rows);
        let pieces = index.postings.scores("apple pear");
        let whole = index.whole.scores("apple pear");
        let actual = index.scores("apple pear");
        assert_eq!(actual[0], 0.75 * pieces[0] + 0.25 * whole[0]);
        assert_eq!(actual[1], 0.75 * pieces[1] + 0.25 * whole[0]);
        assert_eq!(actual[2], 0.0);
        assert_eq!(actual[3], pieces[3]);
        assert!(whole[0] > 0.0);
    }

    #[test]
    fn flatten_and_extend_are_equivalent() {
        let rows = vec![
            entry("apple pear orange", &[(0, 5), (6, 10)]),
            entry("unused", &[]),
            entry("pear apple", &[(0, 4), (5, 10)]),
        ];
        let all = Index::build(&rows);
        let mut incremental = Index::build(&rows[..1]);
        incremental.extend(&rows[1..]);
        for query in ["apple", "pear", "orange", "absent"] {
            assert_eq!(all.scores(query), incremental.scores(query));
        }
        let scores = all.scores("apple");
        assert_eq!(scores.len(), 4);
        assert!(scores[0] > 0.0 && scores[3] > 0.0);
        assert_eq!(scores[1], 0.0);
        assert_eq!(scores[2], 0.0);
        assert_eq!(all.scores("orange"), vec![0.0; 4]);
    }
}
