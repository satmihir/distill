//! Select and render ranked turns within a reading budget.

mod allot;
mod excerpt;
mod exchange;

use crate::history::{Entry, Form, Found, Near, Scored, Search};
use std::collections::{HashMap, HashSet};

/// Show eligible ranked turns in order, sharing the available room between them.
pub(crate) fn show(rows: &[Entry], ask: &Search, ranked: &[Scored]) -> Vec<Found> {
    let mut seen = HashSet::new();
    let mut eligible = Vec::new();
    let mut costs = Vec::new();
    let mut last_score = f32::INFINITY;
    for candidate in ranked {
        let Some(row) = rows.get(candidate.row) else {
            continue;
        };
        if row.passages.get(candidate.passage).is_none()
            || !candidate.score.is_finite()
            || candidate.score > last_score
            || ask.since_ms.is_some_and(|since| row.turn.at_ms < since)
            || ask.until_ms.is_some_and(|until| row.turn.at_ms > until)
            || ask.except == Some(row.turn.session.as_str())
            || row.text.is_empty()
            || !seen.insert(row.turn.id.as_str())
        {
            continue;
        }
        last_score = candidate.score;
        costs.push(tokens(&row.text));
        eligible.push(candidate);
    }
    // Structured agent messages signal that useful evidence may span many long outputs.
    let work = eligible.iter().take(30).any(|candidate| {
        rows[candidate.row]
            .turn
            .parts
            .iter()
            .any(|part| part.form != Form::Said)
    });
    if !work {
        return allot::allot(&costs, ask.hits, ask.room)
            .into_iter()
            .filter_map(|grant| {
                let candidate = eligible[grant.index];
                let row = &rows[candidate.row];
                let text = piece(row, candidate.passage, ask.query, grant.tokens);
                (!text.is_empty()).then(|| Found {
                    id: row.turn.id.clone(),
                    session: row.turn.session.clone(),
                    role: row.turn.role,
                    at_ms: row.turn.at_ms,
                    text: text.to_owned(),
                    score: candidate.score,
                    near: Vec::new(),
                })
            })
            .collect();
    }
    let (eligible, costs) = spread(rows, ask.hits, eligible, costs);
    // Every hit keeps a least excerpt before any room goes to the turns around hits.
    let chosen = &eligible[..eligible.len().min(ask.hits)];
    let near = neighbors(rows, ask, chosen);
    let wanted: HashSet<usize> = near.iter().map(|&(_, row)| row).collect();
    let best: HashMap<usize, usize> = ranked
        .iter()
        .filter(|c| wanted.contains(&c.row))
        .map(|c| (c.row, c.passage))
        .collect();
    let near_costs: Vec<usize> = near
        .iter()
        .map(|&(_, row)| tokens(&rows[row].text))
        .collect();
    let spare = ask
        .room
        .saturating_sub(chosen.len().saturating_mul(allot::MIN_EXCERPT));
    let near_room = spare.min(ask.room / NEAR_SHARE.1 * NEAR_SHARE.0);
    let near_grants = allot::allot_near(&near_costs, near_room);
    let room = ask.room - near_grants.iter().map(|g| g.tokens).sum::<usize>();
    allot::allot_work(&costs, ask.hits, room)
        .into_iter()
        .filter_map(|grant| {
            let candidate = eligible[grant.index];
            let row = &rows[candidate.row];
            let text = piece(row, candidate.passage, ask.query, grant.tokens);
            let beside = near_grants
                .iter()
                .filter(|g| near[g.index].0 == grant.index)
                .filter_map(|g| {
                    let entry = &rows[near[g.index].1];
                    let text = piece(
                        entry,
                        spoken(entry, best.get(&near[g.index].1).copied()),
                        ask.query,
                        g.tokens,
                    );
                    (!text.is_empty()).then(|| Near {
                        id: entry.turn.id.clone(),
                        role: entry.turn.role,
                        at_ms: entry.turn.at_ms,
                        text: text.to_owned(),
                    })
                })
                .collect();
            (!text.is_empty()).then(|| Found {
                id: row.turn.id.clone(),
                session: row.turn.session.clone(),
                role: row.turn.role,
                at_ms: row.turn.at_ms,
                text: text.to_owned(),
                score: candidate.score,
                near: beside,
            })
        })
        .collect()
}

// The most hits from one exchange: its frame comes with the first, so more of it add little.
const EXCHANGE_HITS: usize = 2;

// Moves the hits past an exchange's share behind the others, which keep their order.
fn spread<'a>(
    rows: &[Entry],
    hits: usize,
    ranked: Vec<&'a Scored>,
    costs: Vec<usize>,
) -> (Vec<&'a Scored>, Vec<usize>) {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    let (mut first, mut rest) = (Vec::new(), Vec::new());
    for pair in ranked.into_iter().zip(costs) {
        let opening = exchange::opening(rows, pair.0.row).filter(|_| first.len() < hits);
        let count = opening.map(|row| counts.entry(row).or_default());
        match count {
            Some(count) if *count == EXCHANGE_HITS => rest.push(pair),
            Some(count) => {
                *count += 1;
                first.push(pair);
            }
            None if first.len() < hits => first.push(pair),
            None => rest.push(pair),
        }
    }
    first.extend(rest);
    first.into_iter().unzip()
}

// The most of the room that the turns around hits may take, as a fraction.
const NEAR_SHARE: (usize, usize) = (2, 5);

fn tokens(text: &str) -> usize {
    text.chars().count().div_ceil(4)
}

// A turn whole if its room allows, else an excerpt of it around a passage.
fn piece<'a>(row: &'a Entry, passage: usize, query: &str, room: usize) -> &'a str {
    if room >= tokens(&row.text) {
        return &row.text;
    }
    let focus = row.passages.get(passage).map_or(0..0, |p| p.start..p.end);
    &row.text[excerpt::cut(&row.text, focus, query, room.saturating_mul(4))]
}

// The passage to show of a turn near a hit: its best for the query if that was said, else the
// first that was said, because a call or a thought is not what frames an exchange.
fn spoken(entry: &Entry, best: Option<usize>) -> usize {
    let said = |p: usize| entry.passages.get(p).is_some_and(|p| p.form == Form::Said);
    best.filter(|&p| said(p))
        .or_else(|| (0..entry.passages.len()).find(|&p| said(p)))
        .unwrap_or(0)
}

// The turns around each chosen hit, with the hit's place: none that is a hit, outside the ask's
// times, empty, or already near an earlier hit.
fn neighbors(rows: &[Entry], ask: &Search, chosen: &[&Scored]) -> Vec<(usize, usize)> {
    let mut taken: HashSet<usize> = chosen.iter().map(|c| c.row).collect();
    let mut near = Vec::new();
    for (place, candidate) in chosen.iter().enumerate() {
        for row in exchange::around(rows, candidate.row) {
            let at = rows[row].turn.at_ms;
            if ask.since_ms.is_some_and(|since| at < since)
                || ask.until_ms.is_some_and(|until| at > until)
                || rows[row].text.is_empty()
                || !taken.insert(row)
            {
                continue;
            }
            near.push((place, row));
        }
    }
    near
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Form, Part, Passage, Role, Turn};

    fn entry(id: &str, session: &str, at_ms: i64, text: &str) -> Entry {
        Entry {
            turn: Turn {
                id: id.into(),
                session: session.into(),
                role: Role::User,
                at_ms,
                parts: vec![Part {
                    form: Form::Said,
                    text: text.into(),
                }],
            },
            text: text.into(),
            passages: vec![Passage {
                start: 0,
                end: text.len(),
                form: Form::Said,
                vector: vec![],
            }],
        }
    }

    fn ask() -> Search<'static> {
        Search {
            query: "needle",
            since_ms: Some(2),
            until_ms: Some(4),
            except: Some("excluded"),
            hits: usize::MAX,
            room: usize::MAX,
        }
    }

    #[test]
    fn skips_bad_candidates_without_consuming_places() {
        let rows = vec![
            entry("early", "s", 1, "early"),
            entry("excluded", "excluded", 2, "excluded"),
            entry("empty", "s", 2, ""),
            entry("ok", "s", 2, "αβγδε"),
            entry("ok", "s", 3, "duplicate"),
            entry("last", "s", 4, "last"),
            entry("late", "s", 5, "late"),
        ];
        let ranked = [
            Scored {
                row: 99,
                passage: 0,
                score: 20.0,
            },
            Scored {
                row: 3,
                passage: 99,
                score: 19.0,
            },
            Scored {
                row: 0,
                passage: 0,
                score: 18.0,
            },
            Scored {
                row: 1,
                passage: 0,
                score: 17.0,
            },
            Scored {
                row: 2,
                passage: 0,
                score: 16.0,
            },
            Scored {
                row: 3,
                passage: 0,
                score: f32::NAN,
            },
            Scored {
                row: 3,
                passage: 0,
                score: 10.0,
            },
            Scored {
                row: 4,
                passage: 0,
                score: 9.0,
            },
            Scored {
                row: 6,
                passage: 0,
                score: 8.0,
            },
            Scored {
                row: 5,
                passage: 0,
                score: 7.0,
            },
        ];
        let hits = show(&rows, &ask(), &ranked);
        assert_eq!(
            hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            ["ok", "last"]
        );
        assert_eq!(hits[0].text, "αβγδε");
        assert_eq!(hits[0].score, 10.0);
        assert_eq!(hits[1].score, 7.0);
    }

    #[test]
    fn structured_results_keep_multiple_long_excerpts_with_many_hits() {
        let text = "long output ".repeat(400);
        let mut rows: Vec<_> = (0..5)
            .map(|i| entry(&i.to_string(), "s", 2, &text))
            .collect();
        rows[1].turn.parts[0].form = Form::Output;
        let ranked: Vec<_> = (0..5)
            .map(|row| Scored {
                row,
                passage: 0,
                score: (5 - row) as f32,
            })
            .collect();
        let request = Search {
            hits: usize::MAX,
            room: 1000,
            ..ask()
        };
        let work = show(&rows, &request, &ranked);
        assert_eq!(work.len(), 5);
        assert!(work.iter().all(|hit| hit.text.chars().count() >= 600));
        assert!(
            work.iter()
                .map(|hit| hit.text.chars().count().div_ceil(4))
                .sum::<usize>()
                <= request.room
        );
        rows[1].turn.parts[0].form = Form::Said;
        let conversation = show(&rows, &request, &ranked);
        assert!(conversation.len() < work.len());
    }

    #[test]
    fn a_hit_in_agent_work_brings_its_exchange_within_the_room() {
        let long = "the answer was to keep the index on disk ".repeat(100);
        let mut rows = vec![
            entry("prompt", "s", 2, "where should the index live?"),
            entry("call", "s", 2, &"grep index src ".repeat(200)),
            entry("answer", "s", 2, &long),
            entry("next", "s", 2, "good, do that"),
        ];
        rows[1].turn.role = Role::Tool;
        rows[1].turn.parts[0].form = Form::Output;
        rows[2].turn.role = Role::Assistant;
        let ranked = [Scored {
            row: 1,
            passage: 0,
            score: 1.0,
        }];
        let request = Search {
            hits: 1,
            room: 1000,
            ..ask()
        };
        let hits = show(&rows, &request, &ranked);
        let near: Vec<&str> = hits[0].near.iter().map(|n| n.id.as_str()).collect();
        assert_eq!(near, ["prompt", "answer", "next"]);
        assert_eq!(hits[0].near[0].text, rows[0].text);
        assert!(long.contains(&hits[0].near[1].text));
        let given =
            tokens(&hits[0].text) + hits[0].near.iter().map(|n| tokens(&n.text)).sum::<usize>();
        assert!(given <= request.room && given > request.room / 2);
        let tight = show(
            &rows,
            &Search {
                room: 150,
                ..request
            },
            &ranked,
        );
        assert!(tight[0].near.is_empty());
    }

    #[test]
    fn a_third_hit_from_one_exchange_gives_way_to_another_exchange() {
        let mut rows = vec![
            entry("p1", "s", 2, "first prompt"),
            entry("a1", "s", 2, "ran a command"),
            entry("a2", "s", 2, "second step"),
            entry("a3", "s", 2, "third step"),
            entry("p2", "s", 2, "second prompt"),
            entry("b1", "s", 2, "another exchange"),
        ];
        for row in [1, 2, 3, 5] {
            rows[row].turn.role = Role::Assistant;
        }
        rows[1].turn.parts[0].form = Form::Call;
        let ranked: Vec<_> = [1, 2, 3, 5]
            .iter()
            .enumerate()
            .map(|(place, &row)| Scored {
                row,
                passage: 0,
                score: (9 - place) as f32,
            })
            .collect();
        let request = Search { hits: 3, ..ask() };
        let ids: Vec<String> = show(&rows, &request, &ranked)
            .into_iter()
            .map(|hit| hit.id)
            .collect();
        assert_eq!(ids, ["a1", "a2", "b1"]);
    }

    #[test]
    fn room_hits_and_focus() {
        let text = format!("{} needle {}", "x ".repeat(600), "y ".repeat(600));
        let rows = vec![
            entry("long", "s", 2, &text),
            entry("short", "s", 3, "short"),
        ];
        let ranked = [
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
        for room in [0, 1, 150, 200, usize::MAX] {
            let hits = show(
                &rows,
                &Search {
                    room,
                    hits: 2,
                    ..ask()
                },
                &ranked,
            );
            assert!(hits.len() <= 2);
            assert!(
                hits.iter()
                    .map(|h| h.text.chars().count().div_ceil(4))
                    .sum::<usize>()
                    <= room
            );
            for hit in &hits {
                assert!(rows
                    .iter()
                    .find(|row| row.turn.id == hit.id)
                    .unwrap()
                    .text
                    .contains(&hit.text));
            }
            if room == 200 {
                assert!(hits[0].text.contains("needle"));
            }
            if room == usize::MAX {
                assert_eq!(hits[0].text, text);
            }
        }
        assert!(show(&rows, &Search { hits: 0, ..ask() }, &ranked).is_empty());
        assert_eq!(show(&rows, &Search { hits: 1, ..ask() }, &ranked).len(), 1);
    }
}
