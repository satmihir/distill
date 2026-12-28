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

#[test]
fn search_uses_one_bounded_judge_call_and_preserves_membership() {
    let dir = tempfile::tempdir().unwrap();
    let mut memory = History::open(dir.path()).unwrap();
    let turns: Vec<_> = (0..40)
        .map(|i| Turn {
            id: i.to_string(),
            session: "session".into(),
            role: Role::User,
            at_ms: i,
            parts: vec![Part {
                form: Form::Said,
                text: format!("searchable text number {i}"),
            }],
        })
        .collect();
    memory.store(&turns, &mut embed).unwrap();
    let ask = Search {
        query: "searchable text",
        since_ms: None,
        until_ms: None,
        except: None,
        hits: 100,
        room: 10000,
    };
    let without = memory.search(&ask, &mut embed, None).unwrap();
    let mut calls = 0;
    let with = memory
        .search(
            &ask,
            &mut embed,
            Some(&mut |_, texts| {
                calls += 1;
                assert_eq!(texts.len(), 30);
                (0..texts.len()).map(|i| i as f32).collect()
            }),
        )
        .unwrap();
    assert_eq!(calls, 1);
    let mut ids = without.iter().map(|hit| &hit.id).collect::<Vec<_>>();
    let mut judged_ids = with.iter().map(|hit| &hit.id).collect::<Vec<_>>();
    ids.sort();
    judged_ids.sort();
    assert_eq!(ids, judged_ids);
    assert_eq!(ids.len(), turns.len());
    assert!(memory
        .search(&ask, &mut embed, Some(&mut |_, _| vec![f32::NAN]))
        .is_err());
}
