use distill::{
    Candidate, Candidates, Effect, Event, Kind, Repetition, Role, Scorer, Turn, Weighted, PIN,
};

const DAY: i64 = 86_400_000;

fn turn(id: &str, session: &str, day: i64, text: &str) -> Turn {
    Turn {
        id: id.into(),
        session: session.into(),
        role: Role::User,
        at_ms: day * DAY,
        text: text.into(),
    }
}

/// Candidate has a fact supported on `days` and helpful in chats on the days in `helped`.
fn candidate(kind: Kind, days: &[i64], helped: &[i64], contradicted: &[i64]) -> Candidate {
    let event = |effect| {
        move |day: &i64| Event {
            turn: format!("{effect:?}{day}"),
            session: format!("chat{day}"),
            at_ms: day * DAY,
            effect,
        }
    };
    let mut events: Vec<Event> = days.iter().map(event(Effect::Supports)).collect();
    events.extend(helped.iter().map(event(Effect::Helps)));
    events.extend(contradicted.iter().map(event(Effect::Contradicts)));
    Candidate {
        id: 1,
        text: "A fact.".into(),
        kind,
        events,
    }
}

#[test]
fn evidence_gathers_on_one_fact_and_keeps_its_days() {
    let dir = tempfile::tempdir().unwrap();
    let candidates = Candidates::new(dir.path());
    let first = turn("1", "a", 1, "My sister Nell moved to Lima.");
    let new = r#"```json
{"new":[{"fact":"Has a sister named Nell.","kind":"person"}]}
```"#;
    candidates.observe(&first, new).unwrap();
    // Reading the same turn again adds nothing.
    candidates.observe(&first, new).unwrap();
    let question = candidates.question("Nell likes Lima.").unwrap();
    assert!(
        question.contains(r#""fact":"Has a sister named Nell.","id":1"#),
        "{question}"
    );
    let later = turn("2", "b", 5, "Nell likes Lima.");
    candidates
        .observe(&later, r#"{"supports":[1,99]}"#)
        .unwrap();
    // A search for this message's words would find the fact, so it was not needed.
    let named = turn("3", "c", 6, "What should Nell read?");
    candidates.observe(&named, r#"{"helps":[1]}"#).unwrap();
    let unnamed = turn("4", "d", 7, "Plan our Saturday.");
    candidates.observe(&unnamed, r#"{"helps":[1]}"#).unwrap();
    let list = Candidates::new(dir.path()).list().unwrap();
    assert_eq!(list.len(), 1);
    let events: Vec<_> = list[0]
        .events
        .iter()
        .map(|e| (e.turn.as_str(), e.effect))
        .collect();
    let want = [
        ("1", Effect::Supports),
        ("2", Effect::Supports),
        ("4", Effect::Helps),
    ];
    assert_eq!(events, want);
}

#[test]
fn an_answer_that_is_not_an_observation_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let candidates = Candidates::new(dir.path());
    let said = turn("1", "a", 1, "Hello.");
    for reply in [
        "",
        "I found nothing.",
        "} {",
        r#"{"new":[{"fact":"x","kind":"odd"}]}"#,
    ] {
        assert!(candidates.observe(&said, reply).is_err(), "{reply}");
    }
    let secret = r#"{"new":[{"fact":"The key is sk-abcdefghijklmnopqrstuvwx.","kind":"work"}]}"#;
    candidates.observe(&said, secret).unwrap();
    assert!(candidates.list().unwrap().is_empty());
}

#[test]
fn forgetting_a_turn_removes_its_evidence_and_what_was_worded_after_it() {
    let dir = tempfile::tempdir().unwrap();
    let candidates = Candidates::new(dir.path());
    let new = |fact: &str| format!(r#"{{"new":[{{"fact":"{fact}","kind":"person"}}]}}"#);
    candidates
        .observe(&turn("1", "a", 1, "x"), &new("Lives in Oslo."))
        .unwrap();
    candidates
        .observe(&turn("2", "a", 2, "y"), &new("Has a cat."))
        .unwrap();
    candidates
        .observe(&turn("3", "b", 3, "z"), r#"{"supports":[1,2]}"#)
        .unwrap();
    candidates.forget(&["1".into()]).unwrap();
    let list = candidates.list().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(
        (list[0].text.as_str(), list[0].events.len()),
        ("Has a cat.", 2)
    );
    let file = std::fs::read_to_string(dir.path().join("candidates.json")).unwrap();
    assert!(!file.contains("Oslo"));
    candidates.forget(&["3".into()]).unwrap();
    assert_eq!(candidates.list().unwrap()[0].events.len(), 1);
}

#[test]
fn facts_every_chat_needs_pass_and_well_supported_interests_do_not() {
    let cases = [
        (
            "an allergy said once",
            candidate(Kind::Safety, &[1], &[], &[]),
            true,
        ),
        (
            "a name said once",
            candidate(Kind::Person, &[1], &[], &[]),
            false,
        ),
        (
            "a child, often, helpful twice",
            candidate(Kind::Person, &[1, 3, 5, 9, 12], &[4, 8], &[]),
            true,
        ),
        (
            "a project, often, helpful in four",
            candidate(Kind::Work, &[1, 2, 5, 6, 8, 12], &[3, 4, 7, 9], &[]),
            true,
        ),
        (
            "an interest on ten days",
            candidate(Kind::Taste, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], &[], &[]),
            false,
        ),
        (
            "a trip",
            candidate(Kind::Passing, &[1, 2, 3], &[2], &[]),
            false,
        ),
        (
            "a home since left",
            candidate(Kind::Person, &[1, 3, 5, 9], &[4, 8], &[11]),
            false,
        ),
        (
            "a doubt since settled",
            candidate(Kind::Person, &[1, 3, 5, 9, 12], &[4, 8], &[2]),
            true,
        ),
    ];
    for (name, candidate, pinned) in cases {
        let score = Weighted.score(&candidate, 13 * DAY);
        assert_eq!(score.probability >= PIN, pinned, "{name}: {score:?}");
    }
    // What the baseline gets wrong: it cannot tell an interest from a fact chats need.
    let interest = candidate(Kind::Taste, &[1, 2, 3, 4, 5], &[], &[]);
    assert!(Repetition.score(&interest, 13 * DAY).probability >= PIN);
}
