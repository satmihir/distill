use super::order;
use crate::history::{Entry, Form, Part, Passage, Role, Search, Turn};

fn entry(id: &str, at_ms: i64, count: usize) -> Entry {
    let text = "example".to_string();
    Entry {
        turn: Turn {
            id: id.into(),
            session: "session".into(),
            role: Role::User,
            at_ms,
            parts: vec![Part {
                form: Form::Said,
                text: text.clone(),
            }],
        },
        text,
        passages: (0..count)
            .map(|_| Passage {
                start: 0,
                end: 7,
                form: Form::Said,
                vector: vec![],
            })
            .collect(),
    }
}

fn ask() -> Search<'static> {
    Search {
        query: "query",
        since_ms: None,
        until_ms: None,
        except: None,
        hits: 10,
        room: 100,
    }
}

#[test]
fn excluded_rows_do_not_affect_statistics_or_results() {
    let rows = vec![entry("a", 0, 1), entry("b", 0, 1), entry("excluded", 0, 1)];
    let first = order(
        &rows,
        &ask(),
        &[true, true, false],
        &[0.6, 0.8, 100.0],
        &[0.1, 0.2, 100.0],
    );
    let second = order(
        &rows,
        &ask(),
        &[true, true, false],
        &[0.6, 0.8, -100.0],
        &[0.1, 0.2, 0.0],
    );
    assert_eq!(
        first
            .iter()
            .map(|c| (c.row, c.passage, c.score.to_bits()))
            .collect::<Vec<_>>(),
        second
            .iter()
            .map(|c| (c.row, c.passage, c.score.to_bits()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn ties_use_time_then_id() {
    let rows = vec![entry("b", 1, 1), entry("c", 2, 1), entry("a", 2, 1)];
    let result = order(&rows, &ask(), &[true; 3], &[0.5; 3], &[0.0; 3]);
    assert_eq!(
        result.iter().map(|c| c.row).collect::<Vec<_>>(),
        vec![2, 1, 0]
    );
}

#[test]
fn passage_blend_and_turn_maxima_are_separate() {
    let rows = vec![entry("a", 0, 2), entry("b", 1, 1)];
    let result = order(
        &rows,
        &ask(),
        &[true, true],
        &[0.9, 0.6, 0.5],
        &[0.0, 1.0, 0.0],
    );
    let a = result.iter().find(|c| c.row == 0).unwrap();
    assert_eq!(a.passage, 0);
    assert!((a.score - 1.0).abs() < 1e-6);
}

#[test]
fn nonfinite_values_are_zero_and_empty_rows_omitted() {
    let mut rows = vec![entry("a", 0, 1), entry("b", 1, 1), entry("c", 2, 0)];
    rows[1].text.clear();
    let result = order(
        &rows,
        &ask(),
        &[true; 3],
        &[f32::NAN, f32::INFINITY],
        &[f32::INFINITY, 0.0],
    );
    assert_eq!(result.len(), 1);
    assert!(result[0].score.is_finite());
}
