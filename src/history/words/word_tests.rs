use super::postings::Postings;
use super::terms;

fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    terms::each(text, |term| out.push(term.to_owned()));
    out
}

#[test]
fn identifier_components_and_wholes() {
    for (input, expected) in [
        ("retry_limit", vec!["retri", "limit", "retrylimit"]),
        ("parseConfig", vec!["pars", "config", "parseconfig"]),
        ("HTTPServer", vec!["http", "server", "httpserver"]),
        ("src/lib.rs", vec!["src", "lib", "rs", "srclibr"]),
        ("foo-bar.baz", vec!["foo", "bar", "baz", "foobarbaz"]),
    ] {
        assert_eq!(tokens(input), expected, "{input}");
    }
}

#[test]
fn normalization_and_caps() {
    assert_eq!(
        tokens("The RUNNING runners and cafés 東京"),
        vec!["run", "runner", "cafés", "東", "京"]
    );
    assert!(tokens(&"x".repeat(200)).is_empty());
    assert_eq!(tokens("ordinary "), vec!["ordinari"]);
}

#[test]
fn bm25_is_incremental_deterministic_and_bounded() {
    let docs = [
        "retry_limit retry_limit",
        "retry limit timeout",
        "other thing",
        "",
    ];
    let mut all = Postings::default();
    for doc in docs {
        all.add(doc);
    }
    let mut split = Postings::default();
    for doc in &docs[..2] {
        split.add(doc);
    }
    let _ = split.scores("retry");
    for doc in &docs[2..] {
        split.add(doc);
    }
    for query in [
        "retry_limit",
        "retry limit",
        "missing",
        "the and",
        "retry retry",
    ] {
        let scores = all.scores(query);
        assert_eq!(scores, split.scores(query));
        assert_eq!(scores, all.scores(query));
        assert!(scores
            .iter()
            .all(|&x| x.is_finite() && (0.0..=1.0).contains(&x)));
    }
    let scores = all.scores("retry_limit");
    assert!(scores[0] > scores[1] && scores[1] > scores[2]);
    assert_eq!(all.scores("nothingmatches"), vec![0.0; docs.len()]);
    assert_eq!(all.scores("retry retry"), all.scores("retry"));
    assert!(Postings::default().scores("word").is_empty());
}
