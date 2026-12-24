//! Shared, read-only live-index view and the mutable in-memory postings.

use std::collections::HashMap;

#[derive(Clone, Copy)]
pub(in crate::index) struct View<'a> {
    pub(in crate::index) segments: &'a [Segment],
    pub(in crate::index) mem: &'a Mem,
    pub(in crate::index) stats: crate::index::Stats,
    pub(in crate::index) nonempty: u64,
}

pub(in crate::index) struct Segment {
    pub(in crate::index) reader: crate::index::store::Reader,
    pub(in crate::index) meta: Vec<Meta>,
    pub(in crate::index) deleted: usize,
    pub(in crate::index) generation: u64,
}

#[derive(Clone, Copy)]
pub(in crate::index) struct Meta {
    pub(in crate::index) date: i64,
    pub(in crate::index) len: u32,
    pub(in crate::index) dead: bool,
}

#[derive(Default)]
pub(in crate::index) struct Mem {
    pub(in crate::index) ids: Vec<String>,
    pub(in crate::index) meta: Vec<Meta>,
    pub(in crate::index) terms: HashMap<String, Vec<(u32, u32)>>,
    pub(in crate::index) deleted: usize,
}

// Lowercase ASCII needs neither Unicode lowercasing nor a token buffer. For all
// other input use the shared tokenizer, including when a non-ASCII letter joins
// an ASCII run or lowercasing expands a character.
fn live_words(text: &str, mut visit: impl FnMut(&str)) {
    if text
        .bytes()
        .any(|b| !b.is_ascii() || b.is_ascii_uppercase())
    {
        crate::index::text::words(text, visit);
        return;
    }
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        i += 1;
        while i < bytes.len() && i - start < 255 && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        visit(&text[start..i]);
    }
}

impl Mem {
    /// Append a document; replacement, deletion and global totals are the caller's responsibility.
    pub(in crate::index) fn push(&mut self, id: &str, text: &str, date: i64) -> u32 {
        let doc = u32::try_from(self.ids.len()).expect("too many in-memory documents");
        let mut len = 0u32;
        live_words(text, |word| {
            self.terms
                .entry(crate::index::stem(word))
                .or_default()
                .push((doc, len));
            len = len.checked_add(1).expect("too many words in document");
        });
        self.ids.push(id.to_owned());
        self.meta.push(Meta {
            date,
            len,
            dead: false,
        });
        doc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_words_match_shared_tokenizer() {
        fn compare(text: &str) {
            let mut original = Vec::new();
            let mut fast = Vec::new();
            crate::index::text::words(text, |w| original.push(w.to_owned()));
            super::live_words(text, |w| fast.push(w.to_owned()));
            assert_eq!(original, fast, "input {text:?}");
        }
        for n in [0, 1, 254, 255, 256, 509, 510, 511, 1021] {
            for prefix in ["", "!", "İ", "A", "猫"] {
                for suffix in ["", "!", "é", "A", "7"] {
                    compare(&format!("{prefix}{}{suffix}", "a".repeat(n)));
                }
            }
        }
        let alphabet = [
            'a', 'z', '0', '9', ' ', '-', '\0', '\n', 'A', 'İ', 'é', '\u{307}', '猫', '🙂',
        ];
        let mut seed = 0xabcdef12345678u64;
        for _ in 0..1000 {
            let mut text = String::new();
            for _ in 0..400 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                text.push(alphabet[seed as usize % alphabet.len()]);
            }
            compare(&text);
        }
        for b in 0u8..=127 {
            compare(&format!("ab{}123", b as char));
        }
        for _ in 0..1000 {
            let mut text = String::new();
            for _ in 0..400 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                const ASCII: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789 !-\n\0";
                text.push(ASCII[seed as usize % ASCII.len()] as char);
            }
            compare(&text);
        }
    }

    #[test]
    fn push_records_order_positions_and_metadata() {
        let mut mem = Mem::default();
        assert_eq!(mem.push("first", "Running, running! CAT", i64::MIN), 0);
        assert_eq!(mem.push("", "cat running", i64::MAX), 1);
        assert_eq!(mem.ids, ["first", ""]);
        assert_eq!(
            (mem.meta[0].date, mem.meta[0].len, mem.meta[0].dead),
            (i64::MIN, 3, false)
        );
        assert_eq!(
            (mem.meta[1].date, mem.meta[1].len, mem.meta[1].dead),
            (i64::MAX, 2, false)
        );
        assert_eq!(
            mem.terms[&crate::index::stem("running")],
            [(0, 0), (0, 1), (1, 1)]
        );
        assert_eq!(mem.terms[&crate::index::stem("cat")], [(0, 2), (1, 0)]);
        assert_eq!(mem.deleted, 0);
    }

    #[test]
    fn empty_and_unicode_and_long_words() {
        let mut mem = Mem::default();
        assert_eq!(mem.push("empty", "...", 0), 0);
        let text = format!("İ {}x", "A".repeat(255));
        assert_eq!(mem.push("unicode", &text, -1), 1);
        assert_eq!(mem.meta[0].len, 0);
        assert_eq!(mem.meta[1].len, 3);
        assert_eq!(mem.terms[&crate::index::stem("i\u{307}")], [(1, 0)]);
        assert_eq!(mem.terms[&crate::index::stem(&"a".repeat(255))], [(1, 1)]);
        assert_eq!(mem.terms[&crate::index::stem("x")], [(1, 2)]);
    }
}
