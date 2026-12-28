//! Choose readable, query-focused excerpts from turns.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

// Word positions are character offsets, while the public result uses byte offsets.
fn words(chars: &[char]) -> Vec<(usize, usize, String)> {
    let mut result = Vec::new();
    let mut start = None;
    for i in 0..=chars.len() {
        if i < chars.len() && chars[i].is_alphanumeric() {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(begin) = start.take() {
            let word = chars[begin..i]
                .iter()
                .flat_map(|c| c.to_lowercase())
                .collect();
            result.push((begin, i, word));
        }
    }
    result
}

fn best_start(chars: &[char], query: &str, low: usize, high: usize, width: usize) -> usize {
    let query_chars: Vec<char> = query.chars().collect();
    let wanted: HashSet<String> = words(&query_chars).into_iter().map(|(_, _, w)| w).collect();
    if wanted.is_empty() {
        return low + (high - low) / 2;
    }
    let all = words(chars);
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for (_, _, word) in &all {
        if wanted.contains(word) {
            *counts.entry(word).or_default() += 1;
        }
    }
    let matching: Vec<_> = all
        .iter()
        .filter_map(|(start, end, word)| {
            counts
                .get(word.as_str())
                .map(|count| (*start, *end, word.as_str(), 1.0 / *count as f64))
        })
        .collect();
    let mut present: HashMap<&str, usize> = HashMap::new();
    let (mut added, mut removed, mut score) = (0, 0, 0.0);
    let (mut best, mut best_score) = (low, -1.0);
    let middle = low + (high - low) / 2;
    for start in low..=high {
        while added < matching.len() && matching[added].1 <= start + width {
            let (_, _, word, weight) = matching[added];
            let count = present.entry(word).or_default();
            if *count == 0 {
                score += weight;
            }
            *count += 1;
            added += 1;
        }
        while removed < added && matching[removed].0 < start {
            let (_, _, word, weight) = matching[removed];
            let count = present.get_mut(word).unwrap();
            *count -= 1;
            if *count == 0 {
                score -= weight;
            }
            removed += 1;
        }
        if score > best_score + 1e-9
            || ((score - best_score).abs() <= 1e-9
                && start.abs_diff(middle) < best.abs_diff(middle))
        {
            best = start;
            best_score = score;
        }
    }
    best
}

// Prefer readable edges without sacrificing much room or a fitting focus passage.
fn snap(
    chars: &[char],
    mut start: usize,
    mut end: usize,
    keep: Option<Range<usize>>,
    width: usize,
) -> Range<usize> {
    let allowance = width / 10;
    let minimum = if width >= 600 && chars.len() >= 600 {
        600
    } else {
        1
    };
    for side in 0..2 {
        let budget = allowance
            .saturating_sub(width - (end - start))
            .min(end - start - minimum);
        let mut chosen = None;
        for kind in 0..3 {
            for distance in 0..=budget {
                let boundary = if side == 0 {
                    start + distance
                } else {
                    end - distance
                };
                if let Some(ref focus) = keep {
                    if (side == 0 && boundary > focus.start) || (side == 1 && boundary < focus.end)
                    {
                        continue;
                    }
                }
                let previous = boundary.checked_sub(1).and_then(|i| chars.get(i));
                let next = chars.get(boundary);
                let matches = match kind {
                    0 => previous == Some(&'\n') || next == Some(&'\n'),
                    1 => matches!(previous, Some('.' | '!' | '?')),
                    _ => {
                        previous.is_some_and(|c| c.is_whitespace())
                            || next.is_some_and(|c| c.is_whitespace())
                    }
                };
                if matches {
                    chosen = Some(boundary);
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        if let Some(boundary) = chosen {
            if side == 0 {
                start = boundary;
            } else {
                end = boundary;
            }
        }
    }
    start..end
}

/// Select a readable, query-focused excerpt as a byte range within the original text.
pub(crate) fn cut(text: &str, focus: Range<usize>, query: &str, max_chars: usize) -> Range<usize> {
    let mut offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    offsets.push(text.len());
    let len = offsets.len() - 1;
    if max_chars == 0 || len == 0 {
        return 0..0;
    }
    if len <= max_chars {
        return 0..text.len();
    }
    let chars: Vec<char> = text.chars().collect();
    let byte_start = focus.start.min(text.len());
    let byte_end = focus.end.min(text.len()).max(byte_start);
    let start = offsets.partition_point(|&i| i <= byte_start) - 1;
    let end = offsets.partition_point(|&i| i < byte_end);
    let width = max_chars;
    let (chosen, keep) = if end - start <= width {
        let low = end.saturating_sub(width);
        let high = start.min(len - width);
        let centered = start.saturating_sub((width - (end - start)) / 2);
        (centered.clamp(low, high), Some(start..end))
    } else {
        (best_start(&chars, query, start, end - width, width), None)
    };
    let range = snap(&chars, chosen, chosen + width, keep, width);
    offsets[range.start]..offsets[range.end]
}

#[cfg(test)]
mod tests {
    use super::cut;

    #[test]
    fn limits_and_unicode() {
        let text = "αβ🙂漢字 xyz";
        assert_eq!(&text[cut(text, 1..8, "", usize::MAX)], text);
        assert_eq!(cut(text, 1..8, "", 0), 0..0);
        let range = cut(text, 1..8, "", 4);
        assert!(text[range.clone()].chars().count() <= 4);
        assert!(range.start <= 1 && range.end >= 8);
        assert_eq!(cut("", 0..100, "", 20), 0..0);
    }

    #[test]
    fn invalid_focus_and_empty_focus_do_not_panic() {
        let text = "aé🙂bcd";
        for focus in [100..200, 5..2, 2..2, 0..0] {
            let range = cut(text, focus, "", 3);
            assert!(!text[range.clone()].is_empty());
            assert!(text[range].chars().count() <= 3);
        }
    }

    #[test]
    fn query_and_rarity_guide_long_focus() {
        let text = format!(
            "{} raretarget {} common {} common",
            "common ".repeat(200),
            "x ".repeat(500),
            "x ".repeat(300)
        );
        let range = cut(&text, 0..text.len(), "raretarget common", 100);
        assert!(text[range].contains("raretarget"));
    }

    #[test]
    fn repeated_common_words_do_not_outweigh_rare_word() {
        let text = format!(
            "{} {} the we about raretarget {}",
            "the we about ".repeat(300),
            "padding ".repeat(100),
            "padding ".repeat(100)
        );
        let range = cut(&text, 0..text.len(), "the we about raretarget", 200);
        assert!(text[range].contains("raretarget"));
    }

    #[test]
    fn fills_room_and_keeps_focus() {
        let text = format!("{} needle {}", "abc ".repeat(500), "def ".repeat(500));
        let focus = text.find("needle").unwrap();
        for width in [600, 601, 1000] {
            let range = cut(&text, focus..focus + 6, "", width);
            assert!(range.start <= focus && range.end >= focus + 6);
            assert!(text[range.clone()].chars().count() >= 600);
            assert!(text[range].chars().count() <= width);
        }
    }

    #[test]
    fn large_input() {
        let text = format!("{} special {}", "α".repeat(50_000), "β".repeat(50_000));
        let range = cut(&text, 0..text.len(), "special", 600);
        assert!(text[range].contains("special"));
    }
}
