use distill::{Form, History, Part, Role, Search, Turn};

fn embed(texts: &[&str]) -> Vec<Vec<f32>> {
    texts
        .iter()
        .map(|_| {
            let mut v = vec![0.0; 384];
            v[0] = 1.0;
            v
        })
        .collect()
}
fn turn(id: &str, text: &str) -> Turn {
    Turn {
        id: id.into(),
        session: "s".into(),
        role: Role::User,
        at_ms: 1,
        parts: vec![Part {
            form: Form::Said,
            text: text.into(),
        }],
    }
}

#[test]
fn dedup_forget_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = History::open(dir.path()).unwrap();
    assert_eq!(
        m.store(
            &[
                turn("a", "blue sky"),
                turn("a", "different"),
                turn("b", "green tree")
            ],
            &mut embed
        )
        .unwrap(),
        2
    );
    let ask = Search {
        query: "blue",
        since_ms: None,
        until_ms: None,
        except: None,
        hits: 2,
        room: 100,
    };
    assert_eq!(m.search(&ask, &mut embed, None).unwrap()[0].id, "a");
    assert_eq!(
        m.forget(&["a".into(), "absent".into(), "a".into()])
            .unwrap(),
        1
    );
    drop(m);
    let mut m = History::open(dir.path()).unwrap();
    assert_eq!(m.len(), 1);
    assert_eq!(m.store(&[turn("a", "blue sky")], &mut embed).unwrap(), 0);
    assert_eq!(m.store(&[turn("c", "red flower")], &mut embed).unwrap(), 1);
    drop(m);
    let mut m = History::open(dir.path()).unwrap();
    assert_eq!(m.len(), 2);
    assert_eq!(m.store(&[turn("a", "blue sky")], &mut embed).unwrap(), 0);

    // Only its owner can read what was said, also after the file was written anew.
    use std::os::unix::fs::PermissionsExt;
    let log = dir.path().join("memory.log").metadata().unwrap();
    assert_eq!(log.permissions().mode() & 0o777, 0o600);
}

#[test]
fn failed_save_rolls_back_store_and_forget() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("memory");
    let backup = dir.path().join("backup");
    let mut m = History::open(&data).unwrap();
    m.store(&[turn("a", "hello")], &mut embed).unwrap();
    std::fs::rename(&data, &backup).unwrap();
    assert!(m.store(&[turn("b", "world")], &mut embed).is_err());
    assert_eq!(m.len(), 1);
    assert!(m.forget(&["a".into()]).is_err());
    assert_eq!(m.len(), 1);
    std::fs::rename(&backup, &data).unwrap();
    drop(m);
    assert_eq!(History::open(&data).unwrap().len(), 1);
}

/// Blank is what a caller without a model gives.
fn blank(texts: &[&str]) -> Vec<Vec<f32>> {
    vec![Vec::new(); texts.len()]
}

#[test]
fn without_a_model_a_search_goes_by_words_until_turns_are_embedded_anew() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = History::open(dir.path()).unwrap();
    let turns = [
        turn("a", "We adopted a gray kitten"),
        turn("b", "The boat needs a new sail"),
        turn("c", "Dinner was good"),
    ];
    m.store(&turns, &mut blank).unwrap();
    let ask = |query| Search {
        query,
        since_ms: None,
        until_ms: None,
        except: None,
        hits: 1,
        room: 1000,
    };
    assert_eq!(
        m.search(&ask("which sail"), &mut blank, None).unwrap()[0].id,
        "b"
    );
    // A model that came later does no harm to what was kept without one.
    assert_eq!(
        m.search(&ask("the kitten"), &mut embed, None).unwrap()[0].id,
        "a"
    );

    let ids = |turns: Vec<&Turn>| -> Vec<String> { turns.iter().map(|t| t.id.clone()).collect() };
    assert_eq!(ids(m.blank()), ["a", "b", "c"]);
    let again: Vec<Turn> = m.blank().into_iter().cloned().collect();
    let again: Vec<&Turn> = again.iter().take(2).collect();
    let prepared = History::prepare(&again, &mut embed).unwrap();
    assert_eq!(m.replace(prepared).unwrap(), 2);
    assert_eq!(ids(m.blank()), ["c"]);
    drop(m);
    let m = History::open(dir.path()).unwrap();
    assert_eq!((m.len(), ids(m.blank())), (3, vec!["c".to_owned()]));
}

#[test]
fn mentioning_gives_only_turns_that_have_a_word_of_the_query() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = History::open(dir.path()).unwrap();
    let mut turns = vec![
        turn("a", "Maren is allergic to walnuts."),
        turn("b", "Our car is a blue Volvo."),
        turn("c", "Walnut cake, with walnuts on top, for Maren."),
    ];
    turns[2].session = "other".into();
    m.store(&turns, &mut embed).unwrap();
    let ask = |query| Search {
        query,
        since_ms: None,
        until_ms: None,
        except: None,
        hits: 10,
        room: 1000,
    };
    let ids = |found: Vec<distill::Found>| -> Vec<String> {
        found.into_iter().map(|found| found.id).collect()
    };
    assert_eq!(ids(m.mentioning(&ask("walnut"))), ["c", "a"]);
    assert!(m.mentioning(&ask("zebras")).is_empty());
    let elsewhere = Search {
        except: Some("other"),
        ..ask("Maren's walnuts")
    };
    assert_eq!(ids(m.mentioning(&elsewhere)), ["a"]);
}
