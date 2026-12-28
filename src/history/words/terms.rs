//! Shared lexical analysis for indexed passages and queries.

#[path = "porter.rs"]
mod porter;
pub(crate) use porter::stem;

const MAX_TERM: usize = 64;

fn stop(word: &str) -> bool {
    matches!(
        word,
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "be"
            | "been"
            | "being"
            | "but"
            | "by"
            | "can"
            | "could"
            | "did"
            | "do"
            | "does"
            | "doing"
            | "for"
            | "from"
            | "had"
            | "has"
            | "have"
            | "having"
            | "he"
            | "her"
            | "hers"
            | "him"
            | "his"
            | "how"
            | "i"
            | "if"
            | "in"
            | "into"
            | "is"
            | "it"
            | "its"
            | "me"
            | "my"
            | "of"
            | "on"
            | "or"
            | "our"
            | "ours"
            | "she"
            | "should"
            | "so"
            | "than"
            | "that"
            | "the"
            | "their"
            | "theirs"
            | "them"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "to"
            | "too"
            | "was"
            | "we"
            | "were"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "why"
            | "will"
            | "with"
            | "would"
            | "you"
            | "your"
            | "yours"
    )
}

fn cjk(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff | 0x20000..=0x323af | 0x3040..=0x30ff | 0x31f0..=0x31ff | 0xac00..=0xd7af | 0x1100..=0x11ff)
}

fn emit(word: &str, visit: &mut impl FnMut(&str)) {
    if word.is_empty() || word.len() > MAX_TERM || stop(word) {
        return;
    }
    if word.bytes().all(|b| b.is_ascii_lowercase()) {
        let stem = porter::stem(word);
        visit(&stem);
    } else {
        visit(word);
    }
}

fn part(part: &mut String, count: &mut usize, visit: &mut impl FnMut(&str)) {
    if !part.is_empty() {
        *count += 1;
        emit(part, visit);
        part.clear();
    }
}

fn group(
    part_buf: &mut String,
    joined: &mut String,
    count: &mut usize,
    visit: &mut impl FnMut(&str),
) {
    part(part_buf, count, visit);
    if *count > 1 {
        emit(joined, visit);
    }
    joined.clear();
    *count = 0;
}

/// Visits normalized terms, including both identifier components and their joined form.
pub(crate) fn each(text: &str, mut visit: impl FnMut(&str)) {
    let mut part_buf = String::new();
    let mut joined = String::new();
    let mut count = 0;
    let mut chars = text.chars().peekable();
    let mut previous: Option<char> = None;
    while let Some(c) = chars.next() {
        if cjk(c) {
            group(&mut part_buf, &mut joined, &mut count, &mut visit);
            let mut bytes = [0; 4];
            visit(c.encode_utf8(&mut bytes));
            previous = None;
        } else if c.is_alphanumeric() {
            let next = chars.peek().copied();
            let camel = previous.is_some_and(|p| {
                (p.is_lowercase() && c.is_uppercase())
                    || (p.is_uppercase()
                        && c.is_uppercase()
                        && next.is_some_and(char::is_lowercase))
            });
            if camel {
                part(&mut part_buf, &mut count, &mut visit);
            }
            // Retain a sentinel beyond the cap, rather than indexing a truncated hash.
            if part_buf.len() <= MAX_TERM {
                part_buf.extend(c.to_lowercase());
            }
            if joined.len() <= MAX_TERM {
                joined.extend(c.to_lowercase());
            }
            previous = Some(c);
        } else if matches!(c, '_' | '-' | '.' | '/')
            && previous.is_some()
            && chars
                .peek()
                .is_some_and(|c| c.is_alphanumeric() && !cjk(*c))
        {
            part(&mut part_buf, &mut count, &mut visit);
            previous = None;
        } else {
            group(&mut part_buf, &mut joined, &mut count, &mut visit);
            previous = None;
        }
    }
    group(&mut part_buf, &mut joined, &mut count, &mut visit);
}
