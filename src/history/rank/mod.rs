mod context;
mod exact;
mod fuse;
mod prior;
mod work;

use crate::history::{Entry, Scored, Search};

/// Orders eligible turns by relative relevance, with fusion scores between zero and one before later adjustments.
pub(crate) fn order(
    rows: &[Entry],
    ask: &Search,
    eligible: &[bool],
    semantic: &[f32],
    lexical: &[f32],
) -> Vec<Scored> {
    let mut candidates = fuse::fuse(rows, eligible, semantic, lexical);
    context::adjust(rows, eligible, &mut candidates);
    prior::adjust(rows, ask, eligible, &mut candidates);
    work::adjust(rows, eligible, &mut candidates);
    exact::adjust(rows, ask.query, eligible, lexical, &mut candidates);
    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| rows[b.row].turn.at_ms.cmp(&rows[a.row].turn.at_ms))
            .then_with(|| rows[a.row].turn.id.cmp(&rows[b.row].turn.id))
            .then_with(|| a.row.cmp(&b.row))
    });
    candidates
}

#[cfg(test)]
mod tests;
