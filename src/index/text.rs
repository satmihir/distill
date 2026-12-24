//! The rule for words, shared by documents and queries.

/// Visit normalized words, splitting runs after each 255 input characters.
pub(in crate::index) fn words(text: &str, mut visit: impl FnMut(&str)) {
    let mut buf = String::new();
    let mut len = 0;
    for c in text.chars() {
        if if c.is_ascii() {
            c.is_ascii_alphanumeric()
        } else {
            c.is_alphanumeric()
        } {
            if len == 255 {
                visit(&buf);
                buf.clear();
                len = 0;
            }
            if c.is_ascii() {
                buf.push(c.to_ascii_lowercase());
            } else {
                buf.extend(c.to_lowercase());
            }
            len += 1;
        } else if len != 0 {
            visit(&buf);
            buf.clear();
            len = 0;
        }
    }
    if len != 0 {
        visit(&buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tokenize() {
        let input = format!("DON'T İ ß {}x", "A".repeat(255));
        let mut found = Vec::new();
        words(&input, |s| found.push(s.to_owned()));
        assert_eq!(found, ["don", "t", "i\u{307}", "ß", &"a".repeat(255), "x"]);
    }
}
