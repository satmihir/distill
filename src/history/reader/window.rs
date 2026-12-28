use crate::history::Entry;

const CONTEXT_CHARS: usize = 1600;
const MIN_TEXT_CHARS: usize = 256;

pub(super) fn text<'a>(entry: &'a Entry, passage: usize, query: &str) -> &'a str {
    let text = &entry.text;
    let budget = CONTEXT_CHARS
        .saturating_sub(query.chars().count())
        .max(MIN_TEXT_CHARS);
    let mut boundaries: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    boundaries.push(text.len());
    let chars = boundaries.len() - 1;
    if chars <= budget {
        return text;
    }
    let (start, end) = entry
        .passages
        .get(passage)
        .map(|p| {
            let start = boundaries
                .partition_point(|&b| b < p.start.min(text.len()))
                .min(chars);
            let end = boundaries
                .partition_point(|&b| b < p.end.min(text.len()))
                .min(chars)
                .max(start);
            (start, end)
        })
        .unwrap_or((0, 0));
    let length = end - start;
    let mut from = if length >= budget {
        start
    } else {
        start.saturating_sub((budget - length) / 2)
    };
    from = from.min(chars.saturating_sub(budget));
    let mut to = from + budget;
    // Trim only outside the chosen passage, so a break cannot discard matching text.
    if from < start {
        let limit = (from + 80).min(start);
        if let Some(i) = (from..limit).find(|&i| {
            text[boundaries[i]..boundaries[i + 1]]
                .chars()
                .next()
                .unwrap()
                .is_whitespace()
        }) {
            from = i + 1;
        }
    }
    let lower = if length >= budget {
        from + budget.saturating_sub(80)
    } else {
        end.max(to.saturating_sub(80))
    };
    if lower < to {
        if let Some(i) = (lower..to).rev().find(|&i| {
            text[boundaries[i]..boundaries[i + 1]]
                .chars()
                .next()
                .unwrap()
                .is_whitespace()
        }) {
            to = i;
        }
    }
    &text[boundaries[from]..boundaries[to]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Form, Passage, Role, Turn};

    fn entry(text: String, start: usize, end: usize) -> Entry {
        Entry {
            turn: Turn {
                id: "id".into(),
                session: "s".into(),
                role: Role::Tool,
                at_ms: 0,
                parts: vec![],
            },
            text,
            passages: vec![Passage {
                start,
                end,
                form: Form::Output,
                vector: vec![],
            }],
        }
    }

    #[test]
    fn deep_multibyte_passage_is_visible_and_bounded() {
        let prefix = "あ".repeat(2500);
        let matching = " 深い match here ";
        let text = format!("{prefix}{matching}{}", "界".repeat(2500));
        let e = entry(text, prefix.len(), prefix.len() + matching.len());
        let w = super::text(&e, 0, "query");
        assert!(w.contains(matching));
        assert!(w.chars().count() <= 1595);
        assert!(super::text(&e, 0, &"q".repeat(3000)).contains(matching));
    }

    #[test]
    fn long_passage_starts_at_match_and_empty_passages_are_safe() {
        let prefix = "x".repeat(3000);
        let s = format!("{prefix}match{}", "y".repeat(3000));
        let mut e = entry(s, prefix.len(), prefix.len() + 2000);
        assert!(super::text(&e, 0, "q").starts_with("match"));
        e.passages.clear();
        assert!(super::text(&e, 0, "q").chars().count() <= 1599);
    }
}
