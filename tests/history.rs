use distill::{Error, History, Role, Search, Turn};
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

fn turn(id: &str, session: &str, role: Role, at_ms: i64, text: &str) -> Turn {
    Turn {
        id: id.into(),
        session: session.into(),
        role,
        at_ms,
        text: text.into(),
    }
}

fn chats() -> Vec<Turn> {
    vec![
        turn(
            "1",
            "trip",
            Role::User,
            100,
            "We leave for Lisbon with Maren in October",
        ),
        turn(
            "2",
            "trip",
            Role::Assistant,
            101,
            "Lisbon in October is mild. Try the Alfama walks.",
        ),
        turn(
            "3",
            "garden",
            Role::User,
            200,
            "My tomatoes have blight again",
        ),
        turn(
            "4",
            "garden",
            Role::Assistant,
            201,
            "Remove the leaves with blight and water the soil only.",
        ),
    ]
}

fn all(query: &str) -> Search<'_> {
    Search {
        query,
        meaning: None,
        since_ms: None,
        until_ms: None,
        except: None,
        limit: 10,
    }
}

fn ids(history: &mut History, search: &Search) -> Vec<String> {
    let found = history.search(search).unwrap();
    found.into_iter().map(|found| found.turn.id).collect()
}

fn ids_of(ids: &[&str]) -> Vec<String> {
    ids.iter().map(|id| id.to_string()).collect()
}

/// Mentions says whether any file of the folder has the word, in any case.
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

#[test]
fn what_was_said_is_found_after_opening_again() {
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    assert_eq!(history.add(&chats()).unwrap(), 4);
    drop(history);
    let mut history = History::open(dir.path()).unwrap();
    assert_eq!(history.len(), 4);
    let found = history.search(&all("tomato blight")).unwrap();
    assert_eq!(found[0].turn, chats()[2]);
    assert!(ids(&mut history, &all("")).is_empty());
    assert!(ids(&mut history, &all("+\"-(")).is_empty());
}

#[test]
fn whose_words_are_asked_for_comes_first() {
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    history.add(&chats()).unwrap();
    assert_eq!(ids(&mut history, &all("Lisbon in October"))[0], "1");
    assert_eq!(
        ids(
            &mut history,
            &all("What did you suggest for Lisbon in October?")
        )[0],
        "2"
    );
}

#[test]
fn a_search_keeps_to_its_dates_sessions_and_limit() {
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    history.add(&chats()).unwrap();
    let query = all("Lisbon blight");
    let cases = [
        (
            Search {
                since_ms: Some(200),
                ..query
            },
            vec!["3", "4"],
        ),
        (
            Search {
                until_ms: Some(100),
                ..query
            },
            vec!["1"],
        ),
        (
            Search {
                since_ms: Some(101),
                until_ms: Some(200),
                ..query
            },
            vec!["2", "3"],
        ),
        (
            Search {
                except: Some("garden"),
                ..query
            },
            vec!["1", "2"],
        ),
        (Search { limit: 0, ..query }, vec![]),
    ];
    for (search, want) in cases {
        let mut got = ids(&mut history, &search);
        got.sort();
        assert_eq!(got, want, "{search:?}");
    }
}

#[test]
fn adding_a_turn_again_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    let mut twice = chats();
    twice.extend(chats());
    twice.push(turn("5", "trip", Role::User, 300, " \n"));
    assert_eq!(history.add(&twice).unwrap(), 4);
    assert_eq!(history.add(&chats()).unwrap(), 0);
    assert_eq!(history.len(), 4);
}

#[test]
fn forgetting_leaves_no_trace_and_lasts() {
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    history.add(&chats()).unwrap();
    for word in ["maren", "lisbon", "alfama"] {
        assert!(mentions(dir.path(), word));
    }
    let trip = history.session("trip");
    assert_eq!(trip, ["1", "2"]);
    assert_eq!(history.forget(&trip).unwrap(), 2);
    for reopened in [false, true] {
        if reopened {
            drop(history);
            history = History::open(dir.path()).unwrap();
        }
        for word in ["maren", "lisbon", "alfama"] {
            assert!(!mentions(dir.path(), word), "{word} is still in a file");
        }
        assert!(ids(&mut history, &all("Lisbon Maren Alfama")).is_empty());
        assert!(history.session("trip").is_empty());
        assert_eq!(
            history.add(&chats()).unwrap(),
            0,
            "an import brought it back"
        );
        assert_eq!(ids(&mut history, &all("blight")).len(), 2);
    }
    let again = turn("9", "new", Role::User, 900, "Lisbon was lovely");
    assert_eq!(history.add(&[again]).unwrap(), 1);
    assert_eq!(ids(&mut history, &all("Lisbon")), ["9"]);
}

#[test]
fn a_turn_forgotten_before_it_was_added_stays_out() {
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    assert_eq!(history.forget(&ids_of(&["1"])).unwrap(), 0);
    assert_eq!(history.add(&chats()).unwrap(), 3);
}

#[test]
fn forgetting_cut_short_is_finished_on_opening() {
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    history.add(&chats()).unwrap();
    drop(history);
    // The state after the IDs were saved and nothing more.
    fs::write(dir.path().join("forgetting"), "").unwrap();
    fs::write(dir.path().join("forgotten"), "\"1\"\n\"2\"\n").unwrap();
    let mut history = History::open(dir.path()).unwrap();
    assert!(!mentions(dir.path(), "lisbon"));
    assert!(ids(&mut history, &all("Lisbon")).is_empty());
    assert_eq!(ids(&mut history, &all("blight")).len(), 2);
    assert!(!dir.path().join("forgetting").exists());
}

#[test]
fn a_line_cut_short_is_dropped_and_added_again() {
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    history.add(&chats()[..3]).unwrap();
    drop(history);
    let mut log = fs::OpenOptions::new()
        .append(true)
        .open(dir.path().join("turns.jsonl"))
        .unwrap();
    log.write_all(b"{\"id\":\"4\",\"sess").unwrap();
    let mut history = History::open(dir.path()).unwrap();
    assert_eq!(history.len(), 3);
    assert_eq!(history.add(&chats()).unwrap(), 1);
    drop(history);
    assert_eq!(History::open(dir.path()).unwrap().len(), 4);
}

#[test]
fn a_lost_or_damaged_index_is_made_again() {
    let dir = tempfile::tempdir().unwrap();
    let mut history = History::open(dir.path()).unwrap();
    history.add(&chats()).unwrap();
    drop(history);
    let index = dir.path().join("index");
    fs::remove_dir_all(&index).unwrap();
    let mut history = History::open(dir.path()).unwrap();
    assert_eq!(ids(&mut history, &all("blight")).len(), 2);
    drop(history);
    for entry in fs::read_dir(&index).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            fs::write(path, "damaged").unwrap();
        }
    }
    let mut history = History::open(dir.path()).unwrap();
    assert_eq!(ids(&mut history, &all("blight")).len(), 2);
}

#[test]
fn a_damaged_log_is_an_error_and_is_left_alone() {
    let dir = tempfile::tempdir().unwrap();
    drop(History::open(dir.path()).unwrap());
    let log = dir.path().join("turns.jsonl");
    fs::write(&log, "not a turn\n").unwrap();
    assert!(matches!(History::open(dir.path()), Err(Error::Store(_))));
    assert_eq!(fs::read_to_string(&log).unwrap(), "not a turn\n");
}

#[test]
fn a_folder_is_open_once_and_only_its_owner_can_read_it() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path().join("history");
    let mut history = History::open(&dir).unwrap();
    history.add(&chats()).unwrap();
    history.forget(&ids_of(&["1"])).unwrap();
    assert!(matches!(History::open(&dir), Err(Error::Store(_))));
    let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&dir), 0o700);
    for name in ["turns.jsonl", "forgotten", "lock"] {
        assert_eq!(mode(&dir.join(name)), 0o600, "{name}");
    }
}
