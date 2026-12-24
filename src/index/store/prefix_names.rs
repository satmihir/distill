//! Common byte prefixes for independently addressable sorted term groups.
//!
//! This module is intentionally independent of the table implementation. The
//! caller persists the common prefix once, suffixes consecutively, and one
//! suffix offset per term. Prefixes are bytes, not UTF-8 character boundaries.
use std::cmp::Ordering;

/// Return the common byte prefix length of a sorted, nonempty group.
/// For sorted bytes, the first and last element alone bound the whole group.
pub(super) fn shared_prefix(words: &[&[u8]]) -> usize {
    match (words.first(), words.last()) {
        (Some(first), Some(last)) => first
            .iter()
            .zip(last.iter())
            .take_while(|(a, b)| a == b)
            .count(),
        _ => 0,
    }
}

/// Compare `prefix || suffix` with a complete query without allocating or
/// assuming that the split falls at a UTF-8 boundary.
pub(super) fn compare(prefix: &[u8], suffix: &[u8], query: &[u8]) -> Ordering {
    if query.starts_with(prefix) {
        suffix.cmp(&query[prefix.len()..])
    } else {
        prefix.cmp(query)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_bytes_and_search_order() {
        let long = "z".repeat(255);
        let mut terms = vec![
            "",
            "a",
            "aa",
            "ab",
            "ape",
            "é",
            "ê",
            "中文",
            "中间",
            long.as_str(),
        ];
        terms.sort_unstable();
        for size in [1, 2, 3, 8, 32] {
            for chunk in terms.chunks(size) {
                let words: Vec<_> = chunk.iter().map(|s| s.as_bytes()).collect();
                let n = shared_prefix(&words);
                let prefix = &words[0][..n];
                for word in &words {
                    for query in terms
                        .iter()
                        .map(|s| s.as_bytes())
                        .chain([&b"ad"[..], &b"\xff"[..]])
                    {
                        assert_eq!(compare(prefix, &word[n..], query), word.cmp(&query));
                    }
                }
            }
        }
        let words = ["é".as_bytes(), "ê".as_bytes()];
        assert_eq!(shared_prefix(&words), 1); // split within a UTF-8 character
        assert_eq!(shared_prefix(&[]), 0);
    }
}
