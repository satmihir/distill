use distill::{Error, History, Note, Notes, Reading, Role, Search, Turn};
use std::fs;
use std::path::Path;

const DAY: i64 = 86_400_000;
const HOUR: i64 = 3_600_000;

/// LATE is long after everything that is said here.
const LATE: i64 = 1_000 * DAY;

fn user(id: &str, session: &str, at_ms: i64, text: &str) -> Turn {
    Turn::said(id, session, Role::User, at_ms, text)
}

fn assistant(id: &str, session: &str, at_ms: i64, text: &str) -> Turn {
    Turn::said(id, session, Role::Assistant, at_ms, text)
}

/// Embed stands in for a model: texts that share words get vectors that are near each other.
fn embed(texts: &[&str]) -> Vec<Vec<f32>> {
    let vector = |text: &&str| {
        let mut vector = vec![0.0; 384];
        let lower = text.to_lowercase();
        for word in lower.split(|c: char| !c.is_alphanumeric()) {
            let hash = word
                .bytes()
                .fold(5381usize, |h, b| h.wrapping_mul(33) ^ b as usize);
            vector[hash % 384] += 1.0;
        }
        vector
    };
    texts.iter().map(vector).collect()
}

/// Memory is a history and what was noted of it.
struct Memory {
    dir: tempfile::TempDir,
    history: History,
    notes: Notes,
}

impl Memory {
    fn new(turns: &[Turn]) -> Memory {
        let dir = tempfile::tempdir().unwrap();
        let mut history = History::open(dir.path().join("history")).unwrap();
        history.store(turns, &mut embed).unwrap();
        let notes = Notes::open(dir.path().join("notes")).unwrap();
        Memory {
            dir,
            history,
            notes,
        }
    }

    fn next(&mut self) -> Option<Reading> {
        let day = |at_ms| format!("day {}", at_ms / DAY);
        self.notes
            .next(&self.history, LATE, day, &mut embed)
            .unwrap()
    }

    /// Read has a model answer the next reading with `reply`.
    fn read(&mut self, reply: &str) {
        let reading = self.next().expect("something to read");
        self.notes.apply(&reading, reply, &self.history).unwrap();
    }

    fn forget(&mut self, turn: &str) {
        self.history.forget(&[turn.into()]).unwrap();
        self.notes.forget(&self.history).unwrap();
    }

    fn texts(&self) -> Vec<String> {
        self.notes.list().into_iter().map(|n| n.text).collect()
    }

    /// Mentions says whether any file of the notes has the word, in any case.
    fn mentions(&self, word: &str) -> bool {
        mentions(&self.dir.path().join("notes"), word)
    }
}

fn mentions(dir: &Path, word: &str) -> bool {
    fs::read_dir(dir).unwrap().any(|entry| {
        let path = entry.unwrap().path();
        if path.is_dir() {
            return mentions(&path, word);
        }
        let bytes = fs::read(&path).unwrap().to_ascii_lowercase();
        bytes.windows(word.len()).any(|w| w == word.as_bytes())
    })
}

fn all(query: &str) -> Search<'_> {
    Search {
        query,
        since_ms: None,
        until_ms: None,
        except: None,
        hits: 10,
        room: usize::MAX,
    }
}

fn turns_of(note: &Note) -> Vec<&str> {
    note.said().map(|said| said.turn.as_str()).collect()
}

/// Asked gives the texts of the messages in a question.
fn asked(reading: &Reading) -> Vec<String> {
    let question: serde_json::Value = serde_json::from_str(&reading.question).unwrap();
    let messages = question["messages"].as_array().unwrap();
    let texts = messages.iter().map(|m| m["text"].as_str().unwrap().into());
    texts.collect()
}

#[test]
fn quiet_chats_are_read_once_and_the_oldest_first() {
    let mut memory = Memory::new(&[
        user("b1", "b", 2 * DAY, "second"),
        user("a1", "a", DAY, "first"),
        assistant("a2", "a", DAY + 1, "Shall I book the boat?"),
        user("a3", "a", DAY + HOUR, "yes"),
        user("c1", "c", LATE - 60_000, "still talking"),
    ]);
    let mut read = Vec::new();
    while let Some(reading) = memory.next() {
        read.push(asked(&reading));
        memory.notes.apply(&reading, "{}", &memory.history).unwrap();
    }
    // An answer after a pause is read with what it answers.
    let expected = [
        vec!["first", "Shall I book the boat?"],
        vec!["Shall I book the boat?", "yes"],
        vec!["second"],
    ];
    assert_eq!(read, expected);

    // Being read outlasts the program, and what is said later is read by itself.
    let folder = memory.dir.path().join("notes");
    drop(memory.notes);
    memory.notes = Notes::open(folder).unwrap();
    assert!(memory.next().is_none());
    let later = user("b2", "b", 9 * DAY, "third");
    memory.history.store(&[later], &mut embed).unwrap();
    assert_eq!(asked(&memory.next().unwrap()), ["second", "third"]);
}

#[test]
fn a_long_chat_is_read_in_parts_that_leave_nothing_out() {
    // Two turns share each moment, and a pasted text counts and is shown only in part.
    let turns: Vec<Turn> = (0..60)
        .map(|n| {
            user(
                &format!("t{n}"),
                "a",
                n / 2,
                &format!("{n} {}", "é".repeat(5_000)),
            )
        })
        .collect();
    let mut memory = Memory::new(&turns);
    let mut read = Vec::new();
    while let Some(reading) = memory.next() {
        let texts = asked(&reading);
        assert!(texts.len() < 20, "{} at once", texts.len());
        assert!(texts.iter().all(|text| text.chars().count() == 4_000));
        read.extend(
            texts
                .iter()
                .map(|t| t.split(' ').next().unwrap().to_owned()),
        );
        memory.notes.apply(&reading, "{}", &memory.history).unwrap();
    }
    read.dedup();
    let every: Vec<String> = (0..60).map(|n| n.to_string()).collect();
    assert_eq!(read, every);
}

#[test]
fn notes_gather_by_topic_and_are_corrected() {
    let mut memory = Memory::new(&[
        user("1", "a", DAY, "Saw Mastodon again. Also, we live in Oslo."),
        user("2", "b", 2 * DAY, "Playing Opeth all day, Mastodon too"),
        user("3", "c", 3 * DAY, "We moved to Bergen!"),
    ]);
    memory.read(
        r#"Here you are: ```json
        {"notes":[{"note":"Has seen Mastodon live.","topic":"Music","from":[1]},
                  {"note":"Lives in Oslo.","topic":"Home","from":[1]}]}```"#,
    );
    let question = memory.next().unwrap().question;
    for part in [
        r#""topics":["Music","Home"]"#,
        r#""id":"n1","last_said":"day 1","note":"Has seen Mastodon live.""#,
        r#""by":"user","day":"day 2""#,
    ] {
        assert!(question.contains(part), "{part} in {question}");
    }
    memory.read(
        r#"{"notes":[{"note":"Listens to Opeth.","topic":"music","from":[1]}],
            "again":[{"note":"n1","from":[1]}]}"#,
    );
    memory.read(r#"{"notes":[{"note":"Has lived in Bergen since May.","topic":"Home","from":[1],"replaces":["n2"]}]}"#);

    let texts = [
        "Has lived in Bergen since May.",
        "Has seen Mastodon live.",
        "Listens to Opeth.",
    ];
    assert_eq!(memory.texts(), texts);
    let topics = memory.notes.topics();
    let topics: Vec<_> = topics
        .iter()
        .map(|t| (t.name.as_str(), t.notes, t.at_ms))
        .collect();
    assert_eq!(topics, [("Home", 1, 3 * DAY), ("Music", 2, 2 * DAY)]);
    let notes = memory.notes.list();
    assert_eq!(turns_of(&notes[0]), ["3", "1"]);
    assert_eq!(turns_of(&notes[1]), ["1", "2"]);

    // What was replaced is found no more.
    let current: Vec<String> = notes.into_iter().map(|note| note.id).collect();
    let mut found = |search: &Search| -> Vec<String> {
        let notes = memory.notes.search(search, &mut embed).unwrap();
        notes.into_iter().map(|note| note.id).collect()
    };
    assert!(found(&all("Oslo")).iter().all(|id| current.contains(id)));
    assert_eq!(found(&all("who listens to Opeth"))[0], "n3");
    let recent = Search {
        since_ms: Some(3 * DAY),
        ..all("Mastodon Bergen")
    };
    assert_eq!(found(&recent), ["n4"]);
    let elsewhere = Search {
        except: Some("b"),
        ..all("Mastodon Opeth")
    };
    // The note that rests on that session alone is left out, and the one with the words is first.
    assert_eq!(found(&elsewhere), ["n1", "n4"]);
}

#[test]
fn a_note_has_to_rest_on_the_users_words_and_be_fit_to_keep() {
    let long = "x".repeat(500);
    let cases = [
        ("the assistant's words alone", "Likes golf.", "Sport", "[2]"),
        ("no message", "Likes golf.", "Sport", "[]"),
        (
            "messages that are not there",
            "Likes golf.",
            "Sport",
            "[0, 9]",
        ),
        (
            "a key",
            "The key is sk-abcdefghijklmnopqrstuvwx.",
            "Work",
            "[1]",
        ),
        ("too long", long.as_str(), "Work", "[1]"),
        ("empty", " ", "Work", "[1]"),
        ("no topic", "Likes golf.", "", "[1]"),
        ("a topic too long", "Likes golf.", &long[..50], "[1]"),
    ];
    for (what, note, topic, from) in cases {
        let mut memory = Memory::new(&[
            user("1", "a", DAY, "What is golf?"),
            assistant("2", "a", DAY + 1, "You would love golf."),
        ]);
        memory.read(&format!(
            r#"{{"notes":[{{"note":"{note}","topic":"{topic}","from":{from}}}]}}"#
        ));
        assert!(memory.texts().is_empty(), "{what}");
        assert!(memory.next().is_none(), "{what}");
    }
}

#[test]
fn an_answer_that_is_not_notes_leaves_the_chat_unread() {
    let mut memory = Memory::new(&[user("1", "a", DAY, "We live in Oslo")]);
    let reading = memory.next().unwrap();
    for reply in ["", "Nothing to note.", r#"{"notes":[{"note":"x"}]}"#] {
        let result = memory.notes.apply(&reading, reply, &memory.history);
        assert!(matches!(result, Err(Error::Refused(_))), "{reply}");
    }
    assert!(memory.next().is_some());
}

#[test]
fn a_model_changes_only_notes_it_was_shown() {
    let mut memory = moved();
    let later = user("4", "c", 5 * DAY, "Hello again");
    memory.history.store(&[later], &mut embed).unwrap();
    // The first note was replaced, so it was not shown.
    memory.read(
        r#"{"notes":[{"note":"Says hello.","topic":"Talk","from":[1],"replaces":["n1","n9"]}],
            "again":[{"note":"n1","from":[1]}]}"#,
    );
    let notes = memory.notes.list();
    assert_eq!(turns_of(&notes[0]), ["4"]);
    memory.forget("2");
    assert_eq!(turns_of(&memory.notes.list()[1]), ["1"]);
}

/// Moved is a memory where a note of turn 2 replaced one of turn 1, and turn 3 is on another
/// subject in a note with turn 2.
fn moved() -> Memory {
    let mut memory = Memory::new(&[
        user("1", "a", DAY, "We live in Oslo"),
        user(
            "2",
            "b",
            2 * DAY,
            "We moved to Bergen for the job at Zephyr",
        ),
        user("3", "b", 2 * DAY + 1, "I start in June"),
    ]);
    memory.read(r#"{"notes":[{"note":"Lives in Oslo.","topic":"Home","from":[1]}]}"#);
    memory.read(
        r#"{"notes":[{"note":"Moved from Oslo to Bergen.","topic":"Home","from":[1],"replaces":["n1"]},
                     {"note":"Starts at Zephyr in June.","topic":"Work","from":[1,2]}]}"#,
    );
    memory
}

#[test]
fn forgetting_a_message_removes_its_notes_and_brings_back_what_they_replaced() {
    let mut memory = moved();
    assert!(memory.mentions("bergen") && memory.mentions("zephyr"));
    memory.forget("2");
    assert_eq!(memory.texts(), ["Lives in Oslo."]);
    for word in ["bergen", "zephyr"] {
        assert!(!memory.mentions(word), "{word}");
    }

    // The other message of a removed note is read again, and only that one.
    assert_eq!(asked(&memory.next().unwrap()), ["I start in June"]);
    memory.read(r#"{"notes":[{"note":"Starts something in June.","topic":"Work","from":[1]}]}"#);
    assert!(memory.next().is_none());

    // The subject is not barred: what is said of it later is noted.
    let later = user("4", "c", 5 * DAY, "Bergen is lovely");
    memory.history.store(&[later], &mut embed).unwrap();
    memory.read(r#"{"notes":[{"note":"Finds Bergen lovely.","topic":"Home","from":[1]}]}"#);
    assert_eq!(memory.texts()[0], "Finds Bergen lovely.");
}

#[test]
fn a_note_goes_with_the_message_that_a_note_it_replaced_came_from() {
    let mut memory = moved();
    memory.forget("1");
    assert_eq!(memory.texts(), ["Starts at Zephyr in June."]);
    assert!(!memory.mentions("oslo"));
    // Its other message rests in a note still.
    assert!(memory.next().is_none());
}

#[test]
fn forgetting_a_message_that_only_said_a_note_again_keeps_the_note() {
    let mut memory = Memory::new(&[
        user("1", "a", DAY, "We live in Oslo"),
        user("2", "b", 2 * DAY, "Oslo is home"),
    ]);
    let note = r#"{"notes":[{"note":"Lives in Oslo.","topic":"Home","from":[1]}]}"#;
    memory.read(note);
    // The same words are the same note.
    memory.read(note);
    assert_eq!(turns_of(&memory.notes.list()[0]), ["1", "2"]);
    memory.forget("2");
    assert_eq!(turns_of(&memory.notes.list()[0]), ["1"]);
}

#[test]
fn what_is_forgotten_while_a_model_reads_is_not_noted() {
    let bergen = r#"{"notes":[{"note":"Likes Bergen.","topic":"Home","from":[1]}]}"#;
    // The message that is being read.
    let mut memory = Memory::new(&[
        user("1", "a", DAY, "Bergen is lovely"),
        user("2", "a", DAY + 1, "Is it far?"),
    ]);
    let reading = memory.next().unwrap();
    memory.forget("1");
    memory
        .notes
        .apply(&reading, bergen, &memory.history)
        .unwrap();
    assert!(memory.texts().is_empty());
    assert_eq!(asked(&memory.next().unwrap()), ["Is it far?"]);

    // The message behind a note that the model was shown.
    let mut memory = moved();
    let later = user("4", "c", 5 * DAY, "Bergen again");
    memory.history.store(&[later], &mut embed).unwrap();
    let reading = memory.next().unwrap();
    assert!(reading.question.contains("Moved from Oslo to Bergen."));
    memory.forget("2");
    memory
        .notes
        .apply(&reading, bergen, &memory.history)
        .unwrap();
    assert_eq!(memory.texts(), ["Lives in Oslo."]);
}

#[test]
fn a_wrong_note_goes_with_those_it_replaced_and_stays_away() {
    let mut memory = moved();
    memory.notes.remove("n2").unwrap();
    assert_eq!(memory.texts(), ["Starts at Zephyr in June."]);
    assert!(!memory.mentions("oslo"));
    assert!(memory.next().is_none());
    // A replaced note is not there to be removed.
    assert!(matches!(memory.notes.remove("n1"), Err(Error::NotFound(_))));
}

#[test]
fn notes_are_found_by_what_they_say_in_other_words() {
    let mut memory = Memory::new(&[user("1", "a", DAY, "My tomatoes have blight")]);
    memory.read(
        r#"{"notes":[{"note":"My tomatoes have blight again","topic":"Garden","from":[1]},
                     {"note":"We saw the band last night","topic":"Music","from":[1]}]}"#,
    );
    let search = all("Which band did we see that night?");
    let found = memory.notes.search(&search, &mut embed).unwrap();
    assert_eq!(found[0].topic, "Music");
}

#[test]
fn opening_finishes_what_was_cut_short() {
    let mut memory = moved();
    let folder = memory.dir.path().join("notes");
    let older = fs::read(folder.join("notes.json")).unwrap();

    // Forgetting reached the history and not the notes, then the notes and not their search.
    memory.history.forget(&["2".into()]).unwrap();
    drop(memory.notes);
    memory.notes = Notes::open(&folder).unwrap();
    memory.notes.forget(&memory.history).unwrap();
    assert_eq!(memory.texts(), ["Lives in Oslo."]);
    let newer = fs::read(folder.join("notes.json")).unwrap();
    drop(memory.notes);
    fs::remove_dir_all(folder.join("search")).unwrap();
    fs::write(folder.join("notes.json"), older).unwrap();
    // A search puts the notes back into what is searched.
    let mut notes = Notes::open(&folder).unwrap();
    notes.search(&all("Oslo"), &mut embed).unwrap();
    drop(notes);
    assert!(mentions(&folder.join("search"), "bergen"));
    fs::write(folder.join("notes.json"), newer).unwrap();
    memory.notes = Notes::open(&folder).unwrap();
    assert!(!memory.mentions("bergen"));
    assert_eq!(
        memory.notes.search(&all("Oslo"), &mut embed).unwrap().len(),
        1
    );
}
