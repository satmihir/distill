use crate::error::Error;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

/// LONGEST is how many characters a word may have. A longer one is unknown.
const LONGEST: usize = 100;

/// ACCENTED has the letters that lose an accent, by what is left of them.
const ACCENTED: &[(char, &str)] = &[
    ('a', "àáâãäåāăąǎǟǡǻȁȃȧḁạảấầẩẫậắằẳẵặ"),
    ('b', "ḃḅḇ"),
    ('c', "çćĉċčḉ"),
    ('d', "ďḋḍḏḑḓ"),
    ('e', "èéêëēĕėęěȅȇȩḕḗḙḛḝẹẻẽếềểễệ"),
    ('f', "ḟ"),
    ('g', "ĝğġģǧǵḡ"),
    ('h', "ĥȟḣḥḧḩḫẖ"),
    ('i', "ìíîïĩīĭįǐȉȋḭḯỉị"),
    ('j', "ĵǰ"),
    ('k', "ķǩḱḳḵ"),
    ('l', "ĺļľḷḹḻḽ"),
    ('m', "ḿṁṃ"),
    ('n', "ñńņňǹṅṇṉṋ"),
    ('o', "òóôõöōŏőơǒǫǭȍȏȫȭȯȱṍṏṑṓọỏốồổỗộớờởỡợ"),
    ('p', "ṕṗ"),
    ('r', "ŕŗřȑȓṙṛṝṟ"),
    ('s', "śŝşšșṡṣṥṧṩ"),
    ('t', "ţťțṫṭṯṱẗ"),
    ('u', "ùúûüũūŭůűųưǔǖǘǚǜȕȗṳṵṷṹṻụủứừửữự"),
    ('v', "ṽṿ"),
    ('w', "ŵẁẃẅẇẉẘ"),
    ('x', "ẋẍ"),
    ('y', "ýÿŷȳẏẙỳỵỷỹ"),
    ('z', "źżžẑẓẕ"),
    ('æ', "ǣǽ"),
    ('ø', "ǿ"),
    ('ſ', "ẛ"),
    ('ʒ', "ǯ"),
];

/// Words splits text into the tokens a model knows: words, and pieces of rarer ones.
pub(super) struct Words {
    ids: HashMap<String, usize>,
    accented: HashMap<char, char>,
    start: usize,
    end: usize,
    unknown: usize,
}

#[derive(Deserialize)]
struct Tokenizer {
    model: Model,
}

#[derive(Deserialize)]
struct Model {
    vocab: HashMap<String, usize>,
}

impl Words {
    /// Open reads the words of a model that knows `known` of them.
    pub fn open(path: &Path, known: usize) -> Result<Words, Error> {
        let wrong = |what: &str| Error::Store(format!("tokenizer.json: {what}"));
        let tokenizer: Tokenizer =
            crate::file::read(path)?.ok_or_else(|| wrong("there is no such file"))?;
        let ids = tokenizer.model.vocab;
        if ids.values().any(|id| *id >= known) {
            return Err(wrong("it has words that the model does not know"));
        }
        let special = |name: &str| {
            let id = ids.get(name).copied();
            id.ok_or_else(|| wrong(&format!("it has no {name}")))
        };
        let accented = ACCENTED
            .iter()
            .flat_map(|(plain, accented)| accented.chars().map(|c| (c, *plain)));
        Ok(Words {
            start: special("[CLS]")?,
            end: special("[SEP]")?,
            unknown: special("[UNK]")?,
            accented: accented.collect(),
            ids,
        })
    }

    /// Tokens gives the IDs of a text's tokens between those that mark its start and its end, at
    /// most `limit` in all.
    pub fn tokens(&self, text: &str, limit: usize) -> Vec<usize> {
        let mut tokens = vec![self.start];
        let mut word = String::new();
        // The space ends the last word.
        for c in text.chars().chain([' ']).flat_map(char::to_lowercase) {
            if tokens.len() >= limit {
                break;
            }
            let c = self.accented.get(&c).copied().unwrap_or(c);
            let alone = is_punctuation(c) || is_ideograph(c);
            if alone || c.is_whitespace() {
                self.split(&word, &mut tokens);
                word.clear();
            }
            if alone {
                self.split(c.encode_utf8(&mut [0; 4]), &mut tokens);
            } else if !c.is_whitespace() && !is_dropped(c) {
                word.push(c);
            }
        }
        tokens.truncate(limit - 1);
        tokens.push(self.end);
        tokens
    }

    /// Split adds a word as the longest known piece it starts with, then the longest that follows,
    /// and so on. A word that does not come out even is unknown as a whole.
    fn split(&self, word: &str, tokens: &mut Vec<usize>) {
        if word.is_empty() {
            return;
        }
        let before = tokens.len();
        let mut rest = word;
        while !rest.is_empty() && word.chars().count() <= LONGEST {
            let mark = if rest.len() < word.len() { "##" } else { "" };
            let ends = rest.char_indices().map(|(at, c)| at + c.len_utf8()).rev();
            let known = ends
                .filter_map(|end| Some((end, *self.ids.get(&format!("{mark}{}", &rest[..end]))?)))
                .next();
            let Some((end, id)) = known else { break };
            tokens.push(id);
            rest = &rest[end..];
        }
        if !rest.is_empty() {
            tokens.truncate(before);
            tokens.push(self.unknown);
        }
    }
}

/// Is_dropped says whether a character is an accent that stands by itself or cannot be seen.
fn is_dropped(c: char) -> bool {
    c.is_control()
        || matches!(c, '\u{ad}' | '\u{300}'..='\u{36f}' | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2064}' | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}' | '\u{fffd}')
}

fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(c, '¡' | '§' | '«' | '¶' | '·' | '»' | '¿' | '\u{2010}'..='\u{2027}'
            | '\u{2030}'..='\u{2043}' | '\u{2045}'..='\u{2051}' | '\u{2053}'..='\u{205e}'
            | '\u{3001}'..='\u{3003}' | '\u{3008}'..='\u{3011}' | '\u{3014}'..='\u{301f}'
            | '\u{ff01}'..='\u{ff03}' | '\u{ff05}'..='\u{ff0a}' | '\u{ff0c}'..='\u{ff0f}'
            | '\u{ff1a}' | '\u{ff1b}' | '\u{ff1f}' | '\u{ff20}')
}

/// Is_ideograph says whether a character is a word of its own, as Chinese ones are.
fn is_ideograph(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}'
        | '\u{20000}'..='\u{2ceaf}' | '\u{2f800}'..='\u{2fa1f}')
}
