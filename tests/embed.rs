use distill::{Embedder, Error};
use std::fs;
use std::path::Path;

/// MODEL is a tiny BERT with random weights and a few words.
const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/model");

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
    let texts: Vec<&str> = cases.iter().map(|(text, _)| *text).collect();
    let vectors = embedder.vectors(&texts);
    for ((text, expected), vector) in cases.iter().zip(vectors) {
        for (got, expected) in vector.iter().zip(expected) {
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
