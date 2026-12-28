mod blend;
mod window;

use crate::history::{Entry, Error, Judge, Scored, Search};

pub(crate) fn rerank(
    rows: &[Entry],
    ask: &Search,
    ranked: &mut [Scored],
    judge: Judge,
) -> Result<(), Error> {
    let n = ranked.len().min(30);
    if n < 2 {
        return Ok(());
    }
    let texts: Vec<&str> = ranked[..n]
        .iter()
        .map(|candidate| window::text(&rows[candidate.row], candidate.passage, ask.query))
        .collect();
    let scores = judge(ask.query, &texts);
    if scores.len() != n || scores.iter().any(|x| !x.is_finite()) {
        return Err(Error::Model(
            "the reading model gave no usable scores".into(),
        ));
    }
    blend::apply(&mut ranked[..n], &scores);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Form, Part, Passage, Role, Turn};

    fn row(text: String, start: usize, end: usize) -> Entry {
        Entry {
            turn: Turn {
                id: text.clone(),
                session: "s".into(),
                role: Role::User,
                at_ms: 0,
                parts: vec![Part {
                    form: Form::Said,
                    text: text.clone(),
                }],
            },
            text,
            passages: vec![Passage {
                start,
                end,
                form: Form::Said,
                vector: vec![],
            }],
        }
    }
    fn ask() -> Search<'static> {
        Search {
            query: "query",
            since_ms: None,
            until_ms: None,
            except: None,
            hits: 100,
            room: 10000,
        }
    }

    #[test]
    fn judges_head_once_and_preserves_scores_and_tail() {
        let rows: Vec<_> = (0..35)
            .map(|i| {
                let text = format!("candidate {i}");
                let len = text.len();
                row(text, 0, len)
            })
            .collect();
        let mut ranked: Vec<_> = (0..35)
            .map(|i| Scored {
                row: i,
                passage: 0,
                score: (35 - i) as f32,
            })
            .collect();
        let mut calls = 0;
        rerank(&rows, &ask(), &mut ranked, &mut |_, texts| {
            calls += 1;
            assert_eq!(texts.len(), 30);
            (0..30)
                .map(|i| if i == 10 { 100.0 } else { -(i as f32) })
                .collect()
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert!(ranked.iter().position(|c| c.row == 10).unwrap() < 10);
        assert_eq!(
            ranked.iter().map(|c| c.score).collect::<Vec<_>>(),
            (0..35).map(|i| (35 - i) as f32).collect::<Vec<_>>()
        );
        let mut members = ranked.iter().map(|c| c.row).collect::<Vec<_>>();
        members.sort_unstable();
        assert_eq!(members, (0..35).collect::<Vec<_>>());
        assert_eq!(
            ranked[30..].iter().map(|c| c.row).collect::<Vec<_>>(),
            (30..35).collect::<Vec<_>>()
        );
    }

    #[test]
    fn malformed_response_does_not_mutate_and_single_does_not_call() {
        let rows = vec![row("a".into(), 0, 1), row("b".into(), 0, 1)];
        for response in [vec![1.0], vec![0.0, f32::NAN], vec![0.0, f32::INFINITY]] {
            let mut ranked = vec![
                Scored {
                    row: 0,
                    passage: 0,
                    score: 2.0,
                },
                Scored {
                    row: 1,
                    passage: 0,
                    score: 1.0,
                },
            ];
            assert!(rerank(&rows, &ask(), &mut ranked, &mut |_, _| response.clone()).is_err());
            assert_eq!(
                ranked
                    .iter()
                    .map(|c| (c.row, c.passage, c.score))
                    .collect::<Vec<_>>(),
                vec![(0, 0, 2.0), (1, 0, 1.0)]
            );
        }
        let mut one = [Scored {
            row: 0,
            passage: 0,
            score: 1.0,
        }];
        rerank(&rows, &ask(), &mut one, &mut |_, _| {
            panic!("unnecessary call")
        })
        .unwrap();
        rerank(&rows, &ask(), &mut [], &mut |_, _| {
            panic!("unnecessary call")
        })
        .unwrap();
    }
}
