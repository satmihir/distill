//! Porter stemming for already-lowercased words.

// Compute the properties of a prefix in one pass. A y changes class according
// to the class immediately before it, including across a run of y's.
fn properties(s: &[u8]) -> (usize, bool, bool, bool) {
    let mut previous_consonant = true;
    let mut measure = 0;
    let mut vowel = false;
    let mut last_three = 0u8;
    for (i, &c) in s.iter().enumerate() {
        let consonant = match c {
            b'a' | b'e' | b'i' | b'o' | b'u' => false,
            b'y' => i == 0 || !previous_consonant,
            _ => true,
        };
        if consonant && !previous_consonant {
            measure += 1;
        }
        vowel |= !consonant;
        last_three = ((last_three << 1) | u8::from(consonant)) & 7;
        previous_consonant = consonant;
    }
    let double = s.len() >= 2 && s[s.len() - 1] == s[s.len() - 2] && last_three & 3 == 3;
    let cvc = s.len() >= 3 && last_three == 5 && !matches!(s[s.len() - 1], b'w' | b'x' | b'y');
    (measure, vowel, double, cvc)
}

// Tables are dispatched on the last byte and ordered longest first. Once a
// suffix matches, a failed condition must not fall back to a shorter suffix.
fn replace_step(word: &mut String, rules: &[(&str, &str)], minimum: usize, ion: bool) {
    for &(suffix, replacement) in rules {
        if word.ends_with(suffix) {
            let end = word.len() - suffix.len();
            let prefix = &word.as_bytes()[..end];
            if properties(prefix).0 >= minimum
                && (!ion || suffix != "ion" || matches!(prefix.last(), Some(b's' | b't')))
            {
                word.truncate(end);
                word.push_str(replacement);
            }
            break;
        }
    }
}

/// Applies Porter stemming to lowercase ASCII words.
pub(crate) fn stem(input: &str) -> String {
    if input.len() < 3 || !input.bytes().all(|c| c.is_ascii_lowercase()) {
        return input.to_owned();
    }
    let mut word = input.to_owned();
    if word.ends_with("sses") {
        word.truncate(word.len() - 2);
    } else if word.ends_with("ies") {
        word.truncate(word.len() - 2);
    } else if word.ends_with('s') && !word.ends_with("ss") {
        word.pop();
    }

    let mut removed = false;
    if word.ends_with("eed") {
        let end = word.len() - 3;
        if properties(&word.as_bytes()[..end]).0 > 0 {
            word.pop();
        }
    } else {
        let suffix_len = if word.ends_with("ed") {
            2
        } else if word.ends_with("ing") {
            3
        } else {
            0
        };
        if suffix_len != 0 {
            let end = word.len() - suffix_len;
            if properties(&word.as_bytes()[..end]).1 {
                word.truncate(end);
                removed = true;
            }
        }
    }
    if removed {
        if word.ends_with("at") || word.ends_with("bl") || word.ends_with("iz") {
            word.push('e');
        } else {
            let (m, _, double, cvc) = properties(word.as_bytes());
            if double && !matches!(word.as_bytes().last(), Some(b'l' | b's' | b'z')) {
                word.pop();
            } else if m == 1 && cvc {
                word.push('e');
            }
        }
    }
    if word.ends_with('y') && properties(&word.as_bytes()[..word.len() - 1]).1 {
        word.pop();
        word.push('i');
    }
    let rules2: &[(&str, &str)] = match word.as_bytes().last() {
        Some(b'l') => &[("ational", "ate"), ("tional", "tion")],
        Some(b'i') => &[
            ("entli", "ent"),
            ("ousli", "ous"),
            ("aliti", "al"),
            ("iviti", "ive"),
            ("biliti", "ble"),
            ("enci", "ence"),
            ("anci", "ance"),
            ("abli", "able"),
            ("alli", "al"),
            ("eli", "e"),
        ],
        Some(b'r') => &[("izer", "ize"), ("ator", "ate")],
        Some(b'n') => &[("ization", "ize"), ("ation", "ate")],
        Some(b'm') => &[("alism", "al")],
        Some(b's') => &[("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous")],
        _ => &[],
    };
    replace_step(&mut word, rules2, 1, false);
    let rules3: &[(&str, &str)] = match word.as_bytes().last() {
        Some(b'e') => &[("icate", "ic"), ("ative", ""), ("alize", "al")],
        Some(b'i') => &[("iciti", "ic")],
        Some(b'l') => &[("ical", "ic"), ("ful", "")],
        Some(b's') => &[("ness", "")],
        _ => &[],
    };
    replace_step(&mut word, rules3, 1, false);
    let rules4: &[(&str, &str)] = match word.as_bytes().last() {
        Some(b'l') => &[("al", "")],
        Some(b'e') => &[
            ("ance", ""),
            ("ence", ""),
            ("able", ""),
            ("ible", ""),
            ("ate", ""),
            ("ive", ""),
            ("ize", ""),
        ],
        Some(b'r') => &[("er", "")],
        Some(b'c') => &[("ic", "")],
        Some(b't') => &[("ement", ""), ("ment", ""), ("ant", ""), ("ent", "")],
        Some(b'n') => &[("ion", "")],
        Some(b'u') => &[("ou", "")],
        Some(b'm') => &[("ism", "")],
        Some(b'i') => &[("iti", "")],
        Some(b's') => &[("ous", "")],
        _ => &[],
    };
    replace_step(&mut word, rules4, 2, true);
    if word.ends_with('e') {
        let end = word.len() - 1;
        let (m, _, _, cvc) = properties(&word.as_bytes()[..end]);
        if m > 1 || (m == 1 && !cvc) {
            word.pop();
        }
    }
    if word.ends_with("ll") && properties(word.as_bytes()).0 > 1 {
        word.pop();
    }
    word
}

#[cfg(test)]
mod tests {
    use super::{properties, stem};

    #[test]
    fn classes_and_measure() {
        for (s, m) in [
            ("tr", 0),
            ("ee", 0),
            ("tree", 0),
            ("by", 0),
            ("trouble", 1),
            ("oats", 1),
            ("trees", 1),
            ("ivy", 1),
            ("troubles", 2),
            ("private", 2),
            ("oaten", 2),
        ] {
            assert_eq!(properties(s.as_bytes()).0, m, "{s}");
        }
        assert!(!properties(b"byy").2);
        assert!(properties(b"hopp").2);
        for s in ["hop", "fil"] {
            assert!(properties(s.as_bytes()).3);
        }
        for s in ["snow", "box", "tray"] {
            assert!(!properties(s.as_bytes()).3);
        }
    }

    #[test]
    fn examples_and_boundaries() {
        for (input, expected) in [
            ("caresses", "caress"),
            ("ponies", "poni"),
            ("agreed", "agre"),
            ("motoring", "motor"),
            ("hopping", "hop"),
            ("filing", "file"),
            ("happy", "happi"),
            ("relational", "relat"),
            ("rational", "ration"),
            ("generalizations", "gener"),
            ("oscillators", "oscil"),
            ("controlling", "control"),
            ("probate", "probat"),
            ("rate", "rate"),
            ("cease", "ceas"),
            ("was", "wa"),
            ("is", "is"),
            ("", ""),
            ("éating", "éating"),
            ("Running", "Running"),
            ("a1s", "a1s"),
            ("sky", "sky"),
            ("feed", "feed"),
            ("falling", "fall"),
            ("yale", "yale"),
            ("yering", "yere"),
        ] {
            assert_eq!(stem(input), expected, "{input}");
        }
    }

    #[test]
    fn longest_suffix_wins_even_if_condition_fails() {
        let mut s = String::from("abation");
        // "ab" has m=1, whereas "abat" has m=2.
        super::replace_step(&mut s, &[("ation", ""), ("ion", "")], 2, false);
        assert_eq!(s, "abation");
        let mut s = String::from("abion");
        super::replace_step(&mut s, &[("ion", "")], 1, true);
        assert_eq!(s, "abion");
    }
}
