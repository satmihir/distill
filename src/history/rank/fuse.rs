use crate::history::{Entry, Scored};

fn finite(value: f32) -> f64 {
    if value.is_finite() {
        value as f64
    } else {
        0.0
    }
}

/// Combines query-relative meaning and word scores, retaining the best blended passage per turn.
pub(super) fn fuse(
    rows: &[Entry],
    eligible: &[bool],
    semantic: &[f32],
    lexical: &[f32],
) -> Vec<Scored> {
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    let mut word_max = 0.0_f64;
    let mut offset = 0;
    for (row, entry) in rows.iter().enumerate() {
        if eligible[row] && !entry.text.is_empty() {
            for i in offset..offset + entry.passages.len() {
                let meaning = finite(semantic[i]);
                low = low.min(meaning);
                high = high.max(meaning);
                word_max = word_max.max(finite(lexical[i]));
            }
        }
        offset += entry.passages.len();
    }
    let mut candidates = Vec::new();
    offset = 0;
    for (row, entry) in rows.iter().enumerate() {
        if eligible[row] && !entry.text.is_empty() && !entry.passages.is_empty() {
            let mut best_passage = 0;
            let mut best_blend = -1.0_f64;
            let mut best_meaning = 0.0_f64;
            let mut best_words = 0.0_f64;
            for passage in 0..entry.passages.len() {
                let i = offset + passage;
                let meaning = if high > low {
                    (finite(semantic[i]) - low) / (high - low)
                } else {
                    0.0
                };
                let words = if word_max > 0.0 {
                    finite(lexical[i]).max(0.0) / word_max
                } else {
                    0.0
                };
                let blend = 0.7 * meaning + 0.3 * words;
                if blend > best_blend {
                    best_blend = blend;
                    best_passage = passage;
                }
                best_meaning = best_meaning.max(meaning);
                best_words = best_words.max(words);
            }
            candidates.push(Scored {
                row,
                passage: best_passage,
                score: (0.7 * best_meaning + 0.3 * best_words) as f32,
            });
        }
        offset += entry.passages.len();
    }
    candidates
}
