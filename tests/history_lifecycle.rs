//! Public API integration checks across incremental updates and reopening.

use distill::{Form, Found, History, Part, Role, Search, Turn};
use std::collections::HashSet;
use std::path::Path;

fn turn(id: &str, session: &str, at_ms: i64, text: &str) -> Turn {
    Turn {
        id: id.into(),
        session: session.into(),
        role: Role::User,
        at_ms,
        parts: vec![Part {
            form: Form::Said,
            text: text.into(),
        }],
    }
}

// A deterministic, normalized bag-of-words model; no external model service is needed.
fn vector(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; 384];
    for word in text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        let hash = word
            .to_lowercase()
            .bytes()
            .fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64));
        v[hash as usize % 384] += 1.0;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in &mut v {
            *x /= norm;
        }
    } else {
        v[0] = 1.0;
    }
    v
}

fn store(memory: &mut History, turns: &[Turn]) -> usize {
    let mut chars = 0;
    let count = memory
        .store(turns, &mut |texts| {
            chars += texts.iter().map(|s| s.chars().count()).sum::<usize>();
            texts.iter().map(|s| vector(s)).collect()
        })
        .unwrap();
    let input_chars: usize = turns.iter().map(|t| t.text().chars().count()).sum();
    assert!(
        chars <= input_chars * 3 / 2 + 200 * turns.len(),
        "store embedding budget exceeded"
    );
    count
}

fn search(memory: &mut History, ask: &Search<'_>, judged: bool) -> Vec<Found> {
    let mut embedded = 0;
    let mut calls = 0;
    let mut embed = |texts: &[&str]| {
        embedded += texts.len();
        texts.iter().map(|s| vector(s)).collect()
    };
    let mut judge = |_query: &str, texts: &[&str]| {
        calls += 1;
        assert!(texts.len() <= 30, "judge candidate budget exceeded");
        texts
            .iter()
            .map(|s| s.matches("orchard").count() as f32)
            .collect()
    };
    let hits = memory
        .search(
            ask,
            &mut embed,
            if judged { Some(&mut judge) } else { None },
        )
        .unwrap();
    assert!(embedded <= 2, "search embedding budget exceeded");
    assert!(calls <= 1, "judge called more than once");
    assert!(hits.len() <= ask.hits);
    assert!(
        hits.iter()
            .map(|h| (h.text.chars().count() + 3) / 4)
            .sum::<usize>()
            <= ask.room
    );
    assert_eq!(
        hits.iter().map(|h| &h.id).collect::<HashSet<_>>().len(),
        hits.len()
    );
    assert!(hits.windows(2).all(|pair| pair[0].score >= pair[1].score));
    hits
}

fn assert_absent_from_files(dir: &Path, needle: &[u8]) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            assert_absent_from_files(&path, needle);
        } else if path.is_file() {
            let bytes = std::fs::read(path).unwrap();
            assert!(
                !bytes.windows(needle.len()).any(|w| w == needle),
                "forgotten text remains on disk"
            );
        }
    }
}

#[test]
fn incremental_lifecycle_with_filtering_and_forgetting() {
    let dir = tempfile::tempdir().unwrap();
    let a = turn("a", "keep", 10, "orchard apples ripen in autumn");
    let b = turn(
        "b",
        "excluded",
        20,
        "orchard orchard apples in excluded session",
    );
    let c = turn("c", "keep", 30, "orchard pears are ready for harvest");
    let removed = turn(
        "d",
        "keep",
        20,
        "orchard SECRET_LIFECYCLE_REMOVAL_PHRASE plums",
    );
    let replacement = turn("a", "keep", 10, "orchard replacement must not be stored");
    let mut memory = History::open(dir.path()).unwrap();
    assert_eq!(store(&mut memory, &[a.clone(), b.clone(), a.clone()]), 2);
    assert_eq!(
        store(
            &mut memory,
            &[replacement, c.clone(), removed.clone(), c.clone()]
        ),
        2
    );
    assert_eq!(memory.len(), 4);

    let ask = Search {
        query: "orchard",
        since_ms: Some(10),
        until_ms: Some(30),
        except: Some("excluded"),
        hits: 10,
        room: 1000,
    };
    let before = search(&mut memory, &ask, true);
    assert!(before.iter().any(|h| h.id == "a" && h.text == a.text()));
    assert!(before
        .iter()
        .any(|h| h.id == "d" && h.text == removed.text()));
    assert!(before.iter().all(|h| h.id != "b"));
    assert_eq!(before, search(&mut memory, &ask, true));
    drop(memory);
    let mut memory = History::open(dir.path()).unwrap();
    assert_eq!(memory.len(), 4);
    assert_eq!(before, search(&mut memory, &ask, true));
    assert_eq!(
        memory
            .forget(&["d".into(), "d".into(), "missing".into()])
            .unwrap(),
        1
    );
    assert_eq!(memory.len(), 3);
    assert_eq!(store(&mut memory, &[removed.clone()]), 0);
    assert_absent_from_files(dir.path(), b"SECRET_LIFECYCLE_REMOVAL_PHRASE");
    let after = search(&mut memory, &ask, true);
    assert!(after.iter().all(|h| h.id != "b" && h.id != "d"));
    assert_eq!(after, search(&mut memory, &ask, true));
    drop(memory);
    let mut memory = History::open(dir.path()).unwrap();
    assert_eq!(memory.len(), 3);
    assert_eq!(after, search(&mut memory, &ask, true));
    assert_eq!(store(&mut memory, &[removed]), 0);
    assert_absent_from_files(dir.path(), b"SECRET_LIFECYCLE_REMOVAL_PHRASE");
}

#[test]
fn unicode_room_counts_characters_and_shows_a_contiguous_piece() {
    let dir = tempfile::tempdir().unwrap();
    let original = turn(
        "unicode",
        "s",
        1,
        "orchard 🍎é漢字🙂🍐é漢字🙂🍎é漢字🙂🍐 orchard",
    );
    let mut memory = History::open(dir.path()).unwrap();
    assert_eq!(store(&mut memory, &[original.clone()]), 1);
    let ask = Search {
        query: "orchard",
        since_ms: None,
        until_ms: None,
        except: None,
        hits: 1,
        room: 3,
    };
    let hits = search(&mut memory, &ask, false);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, original.id);
    assert!(!hits[0].text.is_empty());
    assert!(original.text().contains(&hits[0].text));
}
