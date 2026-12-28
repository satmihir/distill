use crate::history::{Entry, Form, Scored};

// A long verbatim phrase is stronger evidence than a model's preference for a summary.
fn phrase(query: &str) -> Option<Vec<char>> {
    let mut pieces = query.split('"');
    let mut quoted = None;
    pieces.next();
    while let (Some(inner), Some(_)) = (pieces.next(), pieces.next()) {
        if inner.split_whitespace().count() >= 4 && inner.chars().count() >= 20 {
            quoted = Some(inner);
            break;
        }
    }
    let query = quoted.unwrap_or(query).trim();
    if query.len() > 512 || query.chars().count() < 20 || query.split_whitespace().count() < 4 {
        return None;
    }
    let mut pattern = Vec::new();
    let mut space = false;
    for ch in query.chars().flat_map(char::to_lowercase) {
        if ch.is_whitespace() {
            if !space {
                pattern.push(' ');
            }
            space = true;
        } else {
            pattern.push(ch);
            space = false;
        }
    }
    Some(pattern)
}

fn prefix(pattern: &[char]) -> Vec<usize> {
    let mut table = vec![0; pattern.len()];
    let mut matched = 0;
    for i in 1..pattern.len() {
        while matched > 0 && pattern[i] != pattern[matched] {
            matched = table[matched - 1];
        }
        if pattern[i] == pattern[matched] {
            matched += 1;
        }
        table[i] = matched;
    }
    table
}

fn find(text: &str, pattern: &[char], table: &[usize]) -> Option<(usize, usize)> {
    let mut matched = 0;
    let mut space = false;
    let mut seen = 0usize;
    let mut starts = vec![0; pattern.len()];
    for (offset, ch) in text.char_indices() {
        let end = offset + ch.len_utf8();
        for ch in ch.to_lowercase() {
            let ch = if ch.is_whitespace() {
                if space {
                    continue;
                }
                space = true;
                ' '
            } else {
                space = false;
                ch
            };
            starts[seen % pattern.len()] = offset;
            seen += 1;
            while matched > 0 && ch != pattern[matched] {
                matched = table[matched - 1];
            }
            if ch == pattern[matched] {
                matched += 1;
            }
            if matched == pattern.len() {
                return Some((starts[(seen - matched) % pattern.len()], end));
            }
        }
    }
    None
}

// Reject most unrelated text cheaply, but retain Unicode characters that lowercase to ASCII.
fn possible_anchor(text: &str, anchor: &str) -> bool {
    if anchor.len() < 3 || !anchor.is_ascii() {
        return true;
    }
    if text
        .as_bytes()
        .windows(anchor.len())
        .any(|window| window.eq_ignore_ascii_case(anchor.as_bytes()))
    {
        return true;
    }
    if text.is_ascii() {
        return false;
    }
    text.chars().filter(|ch| !ch.is_ascii()).any(|ch| {
        ch.to_lowercase()
            .any(|lower| lower.is_ascii() && anchor.as_bytes().contains(&(lower as u8)))
    })
}

/// Favor exact output quotations and focus rendering on their matching passage.
pub(super) fn adjust(
    rows: &[Entry],
    query: &str,
    eligible: &[bool],
    lexical: &[f32],
    candidates: &mut [Scored],
) {
    let Some(pattern) = phrase(query) else {
        return;
    };
    let table = prefix(&pattern);
    let mut offsets = Vec::with_capacity(rows.len());
    let mut offset = 0;
    let mut max_word = 0.0_f32;
    for (i, row) in rows.iter().enumerate() {
        offsets.push(offset);
        if eligible.get(i).copied().unwrap_or(false) {
            for &value in lexical
                .get(offset..offset + row.passages.len())
                .unwrap_or(&[])
            {
                if value.is_finite() {
                    max_word = max_word.max(value);
                }
            }
        }
        offset += row.passages.len();
    }
    if max_word <= 0.0 {
        return;
    }
    let max_score = candidates
        .iter()
        .filter(|c| eligible.get(c.row).copied().unwrap_or(false))
        .map(|c| c.score)
        .filter(|s| s.is_finite())
        .fold(0.0_f32, f32::max);
    let anchor: String = pattern
        .split(|&c| c == ' ')
        .max_by_key(|s| s.len())
        .unwrap_or(&[])
        .iter()
        .collect();
    for candidate in candidates {
        if !eligible.get(candidate.row).copied().unwrap_or(false) {
            continue;
        }
        let row = &rows[candidate.row];
        if !row.passages.iter().enumerate().any(|(i, p)| {
            matches!(p.form, Form::Output)
                && lexical
                    .get(offsets[candidate.row] + i)
                    .is_some_and(|&v| v.is_finite() && v >= 0.5 * max_word)
        }) {
            continue;
        }
        if !possible_anchor(&row.text, &anchor) {
            continue;
        }
        if let Some((start, end)) = find(&row.text, &pattern, &table) {
            if let Some((passage, _)) = row
                .passages
                .iter()
                .enumerate()
                .filter(|(_, p)| matches!(p.form, Form::Output))
                .map(|(i, p)| (i, end.min(p.end).saturating_sub(start.max(p.start))))
                .filter(|(_, overlap)| *overlap > 0)
                .max_by_key(|&(i, overlap)| (overlap, usize::MAX - i))
            {
                candidate.passage = passage;
                candidate.score = max_score + 0.1 + candidate.score * 0.01;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Part, Passage, Role, Turn};

    fn row(text: &str, forms: &[(usize, usize, Form)]) -> Entry {
        Entry {
            turn: Turn {
                id: String::new(),
                session: String::new(),
                role: Role::Tool,
                at_ms: 0,
                parts: vec![Part {
                    form: Form::Output,
                    text: text.into(),
                }],
            },
            text: text.into(),
            passages: forms
                .iter()
                .map(|&(start, end, form)| Passage {
                    start,
                    end,
                    form,
                    vector: vec![],
                })
                .collect(),
        }
    }

    #[test]
    fn phrase_folds_case_whitespace_and_unicode() {
        let query = "the RED alert is here";
        let text = "noise\nThE   Red\nALERT is  here end";
        let p = phrase(query).unwrap();
        let (start, end) = find(text, &p, &prefix(&p)).unwrap();
        assert_eq!(&text[start..end], "ThE   Red\nALERT is  here");
        let p = phrase("red alert is here now").unwrap();
        assert!(find(text, &p, &prefix(&p)).is_none());
        let p = phrase("STRASSE À ÉTÉ bientôt").unwrap();
        assert!(find("Strasse à été BIENTÔT", &p, &prefix(&p)).is_some());
    }

    #[test]
    fn quoted_phrase_and_short_queries() {
        let p = phrase("Where was \"The line is over here\" printed?").unwrap();
        assert_eq!(p.iter().collect::<String>(), "the line is over here");
        assert!(phrase("a short query").is_none());
    }

    #[test]
    fn eligible_output_match_selects_passage_and_rises_above_context() {
        let line = "a unique answer appears right here";
        let text = format!("{}{}{}", "a".repeat(200), line, "z".repeat(200));
        let end = text.len();
        let rows = vec![
            row(&text, &[(0, 180, Form::Output), (180, end, Form::Output)]),
            row(&text, &[(0, end, Form::Output)]),
            row("different", &[(0, 9, Form::Said)]),
        ];
        let mut candidates = vec![
            Scored {
                row: 0,
                passage: 0,
                score: 0.4,
            },
            Scored {
                row: 2,
                passage: 0,
                score: 1.0,
            },
        ];
        adjust(
            &rows,
            line,
            &[true, false, true],
            &[0.1, 0.6, 1000.0, 0.3],
            &mut candidates,
        );
        assert_eq!(candidates[0].passage, 1);
        assert!(candidates[0].score > candidates[1].score);
        assert!(rows[0].text[rows[0].passages[1].start..rows[0].passages[1].end].contains(line));
    }

    #[test]
    fn quoted_match_is_not_raised_without_eligible_lexical_evidence() {
        let line = "a unique answer appears right here";
        let rows = vec![
            row(line, &[(0, line.len(), Form::Output)]),
            row(line, &[(0, line.len(), Form::Output)]),
        ];
        let mut candidates = vec![
            Scored {
                row: 0,
                passage: 0,
                score: 0.4,
            },
            Scored {
                row: 1,
                passage: 0,
                score: 9.0,
            },
        ];
        adjust(&rows, line, &[true, false], &[0.0, 100.0], &mut candidates);
        assert_eq!(candidates[0].score, 0.4);
    }

    #[test]
    #[ignore = "synthetic scan timing"]
    fn scan_38000_long_outputs() {
        let text = format!("é{} some ordinary output text", "x".repeat(2000));
        let rows: Vec<_> = (0..38_000)
            .map(|_| row(&text, &[(0, text.len(), Form::Output)]))
            .collect();
        let eligible = vec![true; rows.len()];
        let lexical = vec![1.0; rows.len()];
        let mut candidates: Vec<_> = (0..rows.len())
            .map(|row| Scored {
                row,
                passage: 0,
                score: 1.0,
            })
            .collect();
        let start = std::time::Instant::now();
        adjust(
            &rows,
            "find an unusual specific output",
            &eligible,
            &lexical,
            &mut candidates,
        );
        println!("38000 long-output scan: {:?}", start.elapsed());
    }
}
