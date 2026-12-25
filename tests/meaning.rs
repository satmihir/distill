use distill::{Embedder, Error, History, Role, Search, Turn, Vector};
use std::fs;
use std::path::Path;

/// MODEL is a tiny BERT with random weights and a few words, so nearness in it means only that two
/// texts are alike.
const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/model");

fn turn(id: &str, session: &str, at_ms: i64, text: &str) -> Turn {
    Turn {
        id: id.into(),
        session: session.into(),
        role: Role::User,
        at_ms,
        text: text.into(),
    }
}

fn near(meaning: &Vector) -> Search<'_> {
    Search {
        query: "",
        meaning: Some(meaning),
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

/// Told is a history whose turns have vectors.
fn told(dir: &Path, embedder: &Embedder) -> History {
    let mut history = History::open(dir).unwrap();
    let turns = [
        turn("1", "a", 100, "My tomatoes have blight"),
        turn("2", "a", 101, "We saw the band last night"),
        turn("3", "b", 200, "again the garden"),
    ];
    history.add(&turns).unwrap();
    embed_all(&mut history, embedder);
    history
}

fn embed_all(history: &mut History, embedder: &Embedder) -> usize {
    let turns = history.unembedded(embedder, usize::MAX).unwrap();
    for turn in &turns {
        let vector = embedder.vector(&turn.text);
        history.embed(&turn.id, &vector).unwrap();
    }
    turns.len()
}

/// The expected numbers are PyTorch's for the same weights, with Hugging Face's tokens.
#[test]
fn vectors_are_those_of_the_reference() {
    let embedder = Embedder::open(MODEL).unwrap();
    let long = "again ".repeat(40);
    let cases = [
        ("", [0.2581, 0.15358, 0.13455, 0.18981]),
        (
            "My tomatoes have blight again!",
            [0.19286, -0.06816, 0.08225, 0.13405],
        ),
        (
            "We saw the band last night, at the CAFÉ... playing\t日本",
            [0.00939, -0.05834, 0.10134, 0.13192],
        ),
        (long.as_str(), [0.34947, 0.07223, 0.03594, 0.17252]),
    ];
    for (text, expected) in cases {
        let vector = format!("{:?}", embedder.vector(text));
        let numbers = vector.split_once('[').unwrap().1;
        for (got, expected) in numbers.split(", ").zip(expected) {
            let got: f32 = got.parse().unwrap();
            assert!((got - expected).abs() < 2e-5, "{text}: {got} {expected}");
        }
    }
}

#[test]
fn a_model_that_is_damaged_or_missing_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    assert!(matches!(
        Embedder::open(dir.path()),
        Err(Error::Store(reason)) if reason.contains("config.json")
    ));
    for name in ["config.json", "tokenizer.json", "model.safetensors"] {
        fs::copy(Path::new(MODEL).join(name), dir.path().join(name)).unwrap();
    }
    let weights = dir.path().join("model.safetensors");
    let whole = fs::read(&weights).unwrap();
    for length in [0, 7, 100, whole.len() - 4] {
        fs::write(&weights, &whole[..length]).unwrap();
        assert!(Embedder::open(dir.path()).is_err(), "{length} bytes");
    }
}

#[test]
fn a_turn_is_found_by_its_meaning_after_opening_again() {
    let dir = tempfile::tempdir().unwrap();
    let embedder = Embedder::open(MODEL).unwrap();
    drop(told(dir.path(), &embedder));
    let mut history = History::open(dir.path()).unwrap();
    assert!(history.unembedded(&embedder, 10).unwrap().is_empty());

    let meaning = embedder.vector("We saw the band last night!");
    assert_eq!(ids(&mut history, &near(&meaning))[0], "2");
    let keeps_to = |change: fn(&mut Search)| {
        let mut search = near(&meaning);
        change(&mut search);
        search
    };
    let later = keeps_to(|search| search.since_ms = Some(102));
    assert_eq!(ids(&mut history, &later), ["3"]);
    let elsewhere = keeps_to(|search| search.except = Some("a"));
    assert_eq!(ids(&mut history, &elsewhere), ["3"]);

    // Words still count, and a turn that has no vector yet is found by them.
    history.add(&[turn("4", "c", 300, "quokkas")]).unwrap();
    let words = keeps_to(|search| search.query = "quokkas");
    assert!(ids(&mut history, &words).contains(&"4".into()));
}

#[test]
fn forgetting_a_turn_removes_its_vector() {
    let dir = tempfile::tempdir().unwrap();
    let embedder = Embedder::open(MODEL).unwrap();
    let mut history = told(dir.path(), &embedder);
    let meaning = embedder.vector("We saw the band last night");
    let file = dir.path().join("vectors");
    let row = |line: usize| {
        let bytes = fs::read(&file).unwrap();
        let size = (bytes.len() - 16) / 3;
        bytes[16 + line * size..][..size].to_vec()
    };
    let kept = row(1);
    assert!(kept.iter().any(|byte| *byte != 0));
    let before = fs::read(&file).unwrap();

    history.forget(&["2".into()]).unwrap();
    assert!(row(1).iter().all(|byte| *byte == 0));
    assert!(!ids(&mut history, &near(&meaning)).contains(&"2".into()));
    // A vector that was being made while its turn was forgotten comes too late.
    history.embed("2", &meaning).unwrap();
    assert!(row(1).iter().all(|byte| *byte == 0));
    drop(history);

    // Forgetting that was cut short before the vector was reached.
    fs::write(&file, before).unwrap();
    fs::write(dir.path().join("forgetting"), "").unwrap();
    History::open(dir.path()).unwrap();
    assert!(row(1).iter().all(|byte| *byte == 0));
}

#[test]
fn vectors_of_another_model_are_made_again() {
    let dir = tempfile::tempdir().unwrap();
    let embedder = Embedder::open(MODEL).unwrap();
    let mut history = told(dir.path(), &embedder);

    let other = tempfile::tempdir().unwrap();
    for name in ["config.json", "tokenizer.json"] {
        fs::copy(Path::new(MODEL).join(name), other.path().join(name)).unwrap();
    }
    let mut weights = fs::read(Path::new(MODEL).join("model.safetensors")).unwrap();
    *weights.last_mut().unwrap() ^= 1;
    fs::write(other.path().join("model.safetensors"), weights).unwrap();
    let other = Embedder::open(other.path()).unwrap();

    // Until then a search by the new model's vector finds nothing by the old ones.
    let meaning = other.vector("We saw the band last night");
    assert!(ids(&mut history, &near(&meaning)).is_empty());
    assert_eq!(embed_all(&mut history, &other), 3);
    assert_eq!(ids(&mut history, &near(&meaning))[0], "2");
    assert_eq!(history.unembedded(&embedder, 10).unwrap().len(), 3);
}
