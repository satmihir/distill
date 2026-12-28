use distill::{Form, History, Part, Role, Search, Turn};
use std::collections::HashSet;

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

fn turn(id: &str, session: &str, at_ms: i64, text: &str) -> Turn {
    Turn {
        id: id.into(),
        session: session.into(),
        at_ms,
        role: Role::User,
        parts: vec![Part {
            form: Form::Said,
            text: text.into(),
        }],
    }
}

#[test]
fn public_search_respects_budget_and_filters() {
    let dir = tempfile::tempdir().unwrap();
    let mut memory = History::open(dir.path()).unwrap();
    let turns = vec![
        turn("a", "one", 1, "needle αβγδεζηθ"),
        turn("b", "excluded", 2, "needle second"),
        turn("c", "one", 3, "needle third"),
        turn("d", "one", 4, "needle fourth"),
    ];
    assert_eq!(memory.store(&turns, &mut embed).unwrap(), 4);
    let all = Search {
        query: "needle",
        since_ms: None,
        until_ms: None,
        except: None,
        hits: usize::MAX,
        room: usize::MAX,
    };
    for ask in [
        all,
        Search { hits: 1, ..all },
        Search { room: 1, ..all },
        Search { room: 0, ..all },
        Search { hits: 0, ..all },
        Search {
            since_ms: Some(2),
            until_ms: Some(3),
            except: Some("excluded"),
            ..all
        },
    ] {
        let shown = memory.search(&ask, &mut embed, None).unwrap();
        assert!(shown.len() <= ask.hits);
        assert!(
            shown
                .iter()
                .map(|hit| hit.text.chars().count().div_ceil(4))
                .sum::<usize>()
                <= ask.room
        );
        assert!(shown
            .windows(2)
            .all(|p| p[0].score >= p[1].score && p[0].score.is_finite()));
        let mut ids = HashSet::new();
        for hit in &shown {
            assert!(ids.insert(&hit.id));
            let turn = turns.iter().find(|turn| turn.id == hit.id).unwrap();
            assert!(!hit.text.is_empty() && turn.text().contains(&hit.text));
            assert!(ask.since_ms.map_or(true, |t| turn.at_ms >= t));
            assert!(ask.until_ms.map_or(true, |t| turn.at_ms <= t));
            assert_ne!(ask.except, Some(turn.session.as_str()));
            if ask.room == usize::MAX {
                assert_eq!(hit.text, turn.text());
            }
        }
        if ask.room == 0 || ask.hits == 0 {
            assert!(shown.is_empty());
        }
        if ask.except.is_some() {
            assert_eq!(shown.len(), 1);
            assert_eq!(shown[0].id, "c");
        }
    }
}

#[test]
fn public_long_turn_shows_query_piece() {
    let dir = tempfile::tempdir().unwrap();
    let mut memory = History::open(dir.path()).unwrap();
    let text = format!("{} uniqueneedle {}", "α ".repeat(1000), "β ".repeat(1000));
    memory
        .store(&[turn("long", "s", 1, &text)], &mut embed)
        .unwrap();
    let ask = Search {
        query: "uniqueneedle",
        since_ms: None,
        until_ms: None,
        except: None,
        hits: 1,
        room: 150,
    };
    let shown = memory.search(&ask, &mut embed, None).unwrap();
    assert_eq!(shown.len(), 1);
    assert!(shown[0].text.contains("uniqueneedle"));
    assert!(text.contains(&shown[0].text));
    assert!(shown[0].text.chars().count() <= 600);
}
