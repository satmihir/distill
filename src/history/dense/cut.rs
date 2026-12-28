use crate::history::{Form, Turn};

const MAX_CHARS: usize = 1200;
const MIN_CUT: usize = 800;
const OVERLAP: usize = 150;
const MIN_LAST: usize = 400;

/// A passage's range and predominant form within a turn's text.
pub(super) struct Cut {
    /// Inclusive UTF-8 byte offset of the passage.
    pub start: usize,
    /// Exclusive UTF-8 byte offset of the passage.
    pub end: usize,
    /// The form covering the most characters in the passage.
    pub form: Form,
}

fn kind(form: Form) -> usize {
    match form {
        Form::Said => 0,
        Form::Thought => 1,
        Form::Call => 2,
        Form::Output => 3,
    }
}

/// Cut the turn's text into overlapping, bounded passages.
pub(super) fn cut(turn: &Turn, text: &str) -> Vec<Cut> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut bytes: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    bytes.push(text.len());
    let mut forms = Vec::with_capacity(chars.len());
    let mut boundaries = vec![false; chars.len() + 1];
    for (i, part) in turn.parts.iter().enumerate() {
        if i > 0 {
            forms.push(part.form);
            boundaries[forms.len()] = true;
        }
        forms.extend(std::iter::repeat(part.form).take(part.text.chars().count()));
    }
    debug_assert_eq!(forms.len(), chars.len());
    let mut cuts = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let limit = (start + MAX_CHARS).min(chars.len());
        let mut end = limit;
        if limit < chars.len() {
            let floor = start + MIN_CUT;
            // Prefer structural boundaries to arbitrary word breaks, but never cut so early
            // that repeated overlap threatens the embedding budget.
            for priority in 0..5 {
                let found = (floor..=limit).rev().find(|&i| match priority {
                    0 => boundaries[i],
                    1 => i >= 2 && chars[i - 1] == '\n' && chars[i - 2] == '\n',
                    2 => chars[i - 1] == '\n',
                    3 => {
                        i < chars.len()
                            && matches!(chars[i - 1], '.' | '!' | '?')
                            && chars[i].is_whitespace()
                    }
                    _ => chars[i - 1].is_whitespace(),
                });
                if let Some(i) = found {
                    end = i;
                    break;
                }
            }
            let remaining = chars.len() - end;
            if remaining + OVERLAP < MIN_LAST {
                end = end
                    .saturating_sub(MIN_LAST - remaining - OVERLAP)
                    .max(floor);
            }
        }
        let mut counts = [0usize; 4];
        for &form in &forms[start..end] {
            counts[kind(form)] += 1;
        }
        let winner = (0..4)
            .max_by_key(|&i| (counts[i], std::cmp::Reverse(i)))
            .unwrap();
        let form = [Form::Said, Form::Thought, Form::Call, Form::Output][winner];
        cuts.push(Cut {
            start: bytes[start],
            end: bytes[end],
            form,
        });
        if end == chars.len() {
            break;
        }
        let target = end.saturating_sub(OVERLAP).max(start + 1);
        // Snap within the overlap, never forward of the old end.
        start = (target..end)
            .find(|&i| chars[i] == '\n')
            .or_else(|| (target..end).find(|&i| chars[i].is_whitespace()))
            .map_or(target, |i| i + 1)
            .min(end);
        // Do not let snapping turn the final passage into a tiny fragment.
        if chars.len() - start < MIN_LAST {
            start = chars.len() - MIN_LAST;
        }
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Part, Role};
    fn turn(parts: Vec<Part>) -> Turn {
        Turn {
            id: "x".into(),
            session: "s".into(),
            role: Role::User,
            at_ms: 0,
            parts,
        }
    }
    #[test]
    fn covers_unicode_long_and_whitespace() {
        for text in [
            "  \n  ".to_string(),
            "猫".repeat(60000),
            "word ".repeat(241),
            format!("{}\n\n{}", "abc ".repeat(500), "z".repeat(250)),
        ] {
            let t = turn(vec![Part {
                form: Form::Output,
                text: text.clone(),
            }]);
            let cuts = cut(&t, &text);
            if text.trim().is_empty() {
                assert!(cuts.is_empty());
                continue;
            }
            let mut end = 0;
            for c in &cuts {
                assert!(c.start <= end);
                assert!(c.end > end);
                assert!(text[c.start..c.end].chars().count() <= 1200);
                end = c.end;
            }
            assert_eq!(end, text.len());
            if cuts.len() > 1 {
                let last = cuts.last().unwrap();
                assert!(text[last.start..last.end].chars().count() >= MIN_LAST);
            }
            let sent: usize = cuts
                .iter()
                .map(|c| text[c.start..c.end].chars().count())
                .sum();
            assert!(sent * 2 <= text.chars().count() * 3 + 400);
        }
    }
    #[test]
    fn merges_parts_and_uses_majority_form() {
        let t = turn(vec![
            Part {
                form: Form::Said,
                text: "hello".into(),
            },
            Part {
                form: Form::Call,
                text: "x".repeat(50),
            },
        ]);
        let text = t.text();
        let cuts = cut(&t, &text);
        assert_eq!(cuts.len(), 1);
        assert_eq!(cuts[0].form, Form::Call);
    }
}
