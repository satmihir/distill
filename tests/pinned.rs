use distill::{Error, Pinned, Source, FACT_BYTES, TOTAL_BYTES};
use std::fs;
use std::os::unix::fs::PermissionsExt;

/// NOON is 2026-12-24 12:00 UTC.
const NOON: i64 = 1_798_113_600_000;
const DAY: i64 = 86_400_000;

fn pinned() -> (tempfile::TempDir, Pinned) {
    let dir = tempfile::tempdir().unwrap();
    let pinned = Pinned::new(dir.path().join("memory"));
    (dir, pinned)
}

fn texts(pinned: &Pinned) -> Vec<String> {
    let facts = pinned.facts().unwrap();
    facts.into_iter().map(|fact| fact.text).collect()
}

#[test]
fn a_fact_reaches_the_next_conversation_with_its_id_and_date() {
    let (dir, pinned) = pinned();
    assert_eq!(pinned.context().unwrap(), None);
    let source = Source {
        session: "chat1".into(),
        turn: Some("reply1".into()),
    };
    let saved = pinned
        .remember(" Bakes\n sourdough. ", None, Some(source.clone()), NOON)
        .unwrap();
    assert!(saved.new);
    assert_eq!(saved.fact.source, Some(source));

    let again = Pinned::new(dir.path().join("memory"));
    let context = again.context().unwrap().unwrap();
    assert!(
        context.ends_with("\n\n- m1 (2026-12-24): Bakes sourdough."),
        "{context}"
    );
    assert_eq!(again.facts().unwrap(), [saved.fact]);
}

#[test]
fn a_replacement_takes_the_old_facts_place_and_undo_brings_it_back() {
    let (_dir, pinned) = pinned();
    pinned.remember("Lives in Oslo.", None, None, NOON).unwrap();
    pinned
        .remember("Has a cat.", None, None, NOON + DAY)
        .unwrap();
    let moved = pinned
        .remember("Lives in Bergen.", Some("m1"), None, NOON + 2 * DAY)
        .unwrap();
    assert_eq!(moved.fact.id, "m3");
    assert_eq!(texts(&pinned), ["Has a cat.", "Lives in Bergen."]);
    assert!(!pinned.context().unwrap().unwrap().contains("Oslo"));

    pinned.undo("m3").unwrap();
    assert_eq!(texts(&pinned), ["Lives in Oslo.", "Has a cat."]);
    assert!(matches!(pinned.undo("m3"), Err(Error::NotFound(_))));

    pinned.undo("m2").unwrap();
    assert_eq!(texts(&pinned), ["Lives in Oslo."]);
}

#[test]
fn a_removed_fact_and_what_it_replaced_leave_no_trace_in_the_folder() {
    let (dir, pinned) = pinned();
    pinned.remember("Lives in Oslo.", None, None, NOON).unwrap();
    pinned
        .remember("Lives in Bergen.", Some("m1"), None, NOON)
        .unwrap();
    pinned.remove("m2").unwrap();
    for entry in fs::read_dir(dir.path().join("memory")).unwrap() {
        let bytes = fs::read(entry.unwrap().path()).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert!(!text.contains("Oslo") && !text.contains("Bergen"), "{text}");
    }
    // A conversation that read the facts must hear that they are gone.
    let context = pinned.context().unwrap().unwrap();
    assert!(context.contains("Nothing is pinned"), "{context}");
    // The subject is open again, under an ID that never meant anything else.
    let fresh = pinned
        .remember("Lives in Bergen.", None, None, NOON)
        .unwrap();
    assert_eq!((fresh.fact.id.as_str(), fresh.new), ("m3", true));
}

#[test]
fn an_edit_changes_the_text_and_date_and_drops_what_was_replaced() {
    let (_dir, pinned) = pinned();
    pinned.remember("Lives in Oslo.", None, None, NOON).unwrap();
    pinned
        .remember("Lives in Bergen.", Some("m1"), None, NOON)
        .unwrap();
    let fact = pinned.edit("m2", "Lives in Tromsø.", NOON + DAY).unwrap();
    assert_eq!((fact.id.as_str(), fact.at_ms), ("m2", NOON + DAY));
    pinned.undo("m2").unwrap();
    assert!(pinned.facts().unwrap().is_empty());
}

#[test]
fn saving_the_same_fact_twice_keeps_one() {
    let (_dir, pinned) = pinned();
    pinned.remember("Has a cat.", None, None, NOON).unwrap();
    let again = pinned
        .remember("has a  cat.", None, None, NOON + DAY)
        .unwrap();
    assert!(!again.new);
    assert_eq!((again.fact.id.as_str(), again.fact.at_ms), ("m1", NOON));
}

#[test]
fn a_full_memory_takes_a_new_fact_only_in_place_of_another() {
    let (_dir, pinned) = pinned();
    let long = |n: usize| format!("{n:03} {}", "x".repeat(FACT_BYTES - 4));
    let mut n = 0;
    let error = loop {
        match pinned.remember(&long(n), None, None, NOON) {
            Ok(_) => n += 1,
            Err(error) => break error,
        }
    };
    assert!(
        matches!(error, Error::Full(bytes) if bytes > TOTAL_BYTES),
        "{error}"
    );
    assert_eq!(pinned.facts().unwrap().len(), n);
    pinned
        .remember(&long(999), Some("m1"), None, NOON)
        .expect("a replacement of the same size fits");
    assert_eq!(pinned.facts().unwrap().len(), n);
}

#[test]
fn text_that_does_not_belong_in_memory_is_refused() {
    let (_dir, pinned) = pinned();
    let long = "x".repeat(FACT_BYTES + 1);
    for text in [
        "",
        " \n ",
        long.as_str(),
        "The key is sk-abcdefghijklmnopqrstuvwx.",
        "TOKEN=ghp_abcdefghijklmnopqrstuvwx",
        "-----BEGIN PRIVATE KEY-----",
    ] {
        let refused = pinned.remember(text, None, None, NOON);
        assert!(matches!(refused, Err(Error::Refused(_))), "{text}");
    }
    let unknown = pinned.remember("Has a cat.", Some("m9"), None, NOON);
    assert!(matches!(unknown, Err(Error::NotFound(_))));
    assert!(pinned.facts().unwrap().is_empty());
    // Ordinary words that hold a key's first letters are fine.
    pinned
        .remember("Runs the risk-assessment-of-suppliers.", None, None, NOON)
        .unwrap();
}

#[test]
fn a_file_that_cannot_be_read_is_left_alone() {
    let (dir, pinned) = pinned();
    pinned.remember("Has a cat.", None, None, NOON).unwrap();
    let path = dir.path().join("memory/pinned.json");
    let mode = fs::metadata(&path).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    for damaged in ["{\"version\":1", "{\"version\":2,\"next\":1,\"facts\":[]}"] {
        fs::write(&path, damaged).unwrap();
        let saved = pinned.remember("Has a dog.", None, None, NOON);
        assert!(matches!(saved, Err(Error::Store(_))));
        assert_eq!(fs::read_to_string(&path).unwrap(), damaged);
    }
}
