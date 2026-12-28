use crate::history::{Entry, Form, Role, Scored, Search};
use std::collections::HashSet;

/// Adjust relevance using the eligible history's speaker and reading-cost distribution.
pub(super) fn adjust(rows: &[Entry], ask: &Search, eligible: &[bool], candidates: &mut [Scored]) {
    // Tool use marks a session as work, while reasoning can also occur in a chat.
    let work_sessions: HashSet<&str> = rows
        .iter()
        .zip(eligible)
        .filter(|(_, allowed)| **allowed)
        .filter(|(row, _)| {
            matches!(row.turn.role, Role::Tool)
                || row
                    .turn
                    .parts
                    .iter()
                    .any(|p| matches!(p.form, Form::Call | Form::Output))
        })
        .map(|(row, _)| row.turn.session.as_str())
        .collect();
    let mut user_log = 0.0_f64;
    let mut assistant_log = 0.0_f64;
    let mut users = 0_u64;
    let mut assistants = 0_u64;
    let mut total = 0_u64;
    let mut costs = Vec::new();
    for (row, &allowed) in rows.iter().zip(eligible) {
        if !allowed || row.text.is_empty() || work_sessions.contains(row.turn.session.as_str()) {
            continue;
        }
        total += 1;
        let chars = row.text.chars().count();
        costs.push(chars.div_ceil(4));
        let length = chars as f64;
        match row.turn.role {
            Role::User => {
                users += 1;
                user_log += (length + 200.0).ln();
            }
            Role::Assistant => {
                assistants += 1;
                assistant_log += (length + 200.0).ln();
            }
            _ => {}
        }
    }
    if users == 0 || assistants == 0 || total == 0 {
        return;
    }
    // Longer assistant responses suggest conversational expansion of personal statements.
    // Very small samples weaken this inference.
    let contrast = (assistant_log / assistants as f64 - user_log / users as f64).max(0.0);
    let confidence = (users.min(assistants) as f64 / 20.0).min(1.0);
    let middle = costs.len() / 2;
    let median = *costs.select_nth_unstable(middle).1;
    let slots = ask.room as f64 / median.max(1) as f64;
    // When hit count binds before reading room, favor relevance rather than cheap turns.
    let budget_pressure = (2.0 * ask.hits as f64 / slots.max(1.0) - 1.0).clamp(0.0, 1.0);
    let conversational = budget_pressure * confidence * contrast.min(1.0);
    for candidate in candidates {
        let row = &rows[candidate.row];
        if work_sessions.contains(row.turn.session.as_str()) {
            continue;
        }
        let cost = row.text.chars().count() as f64;
        let role = if matches!(row.turn.role, Role::User) {
            1.0 + 0.5 * conversational
        } else {
            1.0
        };
        let brevity = (600.0 / (200.0 + cost)).powf(0.15 * conversational);
        let form = match row.passages[candidate.passage].form {
            Form::Said => 1.0,
            _ => 1.0 - 0.05 * conversational,
        };
        candidate.score *= (role * brevity * form) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Part, Passage, Turn};

    fn row(role: Role, form: Form, len: usize, session: String) -> Entry {
        let text = "a".repeat(len);
        Entry {
            turn: Turn {
                id: String::new(),
                session,
                role,
                at_ms: 0,
                parts: vec![Part {
                    form: form.clone(),
                    text: text.clone(),
                }],
            },
            passages: vec![Passage {
                start: 0,
                end: len,
                form,
                vector: vec![],
            }],
            text,
        }
    }

    fn history() -> Vec<Entry> {
        (0..40)
            .map(|i| {
                if i % 2 == 0 {
                    row(Role::User, Form::Said, 100, "shared".into())
                } else {
                    row(Role::Assistant, Form::Said, 2000, "shared".into())
                }
            })
            .collect()
    }

    fn scores(rows: &[Entry], eligible: &[bool]) -> Vec<Scored> {
        let mut result: Vec<_> = (0..rows.len())
            .filter(|&i| eligible[i])
            .map(|row| Scored {
                row,
                passage: 0,
                score: 0.5,
            })
            .collect();
        let ask = Search {
            query: "",
            since_ms: None,
            until_ms: None,
            except: None,
            hits: usize::MAX,
            room: 500,
        };
        adjust(rows, &ask, eligible, &mut result);
        result
    }

    #[test]
    fn conversation_prior_prefers_short_user_turns() {
        let rows = history();
        let result = scores(&rows, &vec![true; rows.len()]);
        assert!(result[0].score > result[1].score);
        assert!(result.iter().all(|c| c.score.is_finite()));
    }

    #[test]
    fn excluded_history_never_changes_weights() {
        let mut rows = history();
        let before = scores(&rows, &vec![true; rows.len()]);
        rows.extend((0..40).map(|i| row(Role::Assistant, Form::Output, 1, i.to_string())));
        let eligible: Vec<_> = (0..rows.len()).map(|i| i < 40).collect();
        let after = scores(&rows, &eligible);
        assert_eq!(
            before.iter().map(|c| c.score.to_bits()).collect::<Vec<_>>(),
            after.iter().map(|c| c.score.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn assistant_thoughts_do_not_disable_conversation_prior() {
        let mut rows = history();
        let before = scores(&rows, &vec![true; rows.len()]);
        for row in &mut rows {
            if matches!(row.turn.role, Role::Assistant) {
                row.turn.parts.insert(
                    0,
                    Part {
                        form: Form::Thought,
                        text: "thinking".into(),
                    },
                );
            }
        }
        let after = scores(&rows, &vec![true; rows.len()]);
        assert!(after[0].score > 0.5);
        assert_eq!(before[0].score.to_bits(), after[0].score.to_bits());
    }

    #[test]
    fn tool_role_marks_work_even_if_its_part_is_said() {
        let mut rows = history();
        rows.push(row(Role::Tool, Form::Said, 10, "shared".into()));
        let result = scores(&rows, &vec![true; rows.len()]);
        assert_eq!(result[0].score, 0.5);
    }

    #[test]
    fn work_sessions_do_not_affect_talk_weights_or_receive_them() {
        let mut rows = history();
        let ask = Search {
            query: "",
            since_ms: None,
            until_ms: None,
            except: None,
            hits: 8,
            room: 5000,
        };
        let mut before = vec![Scored {
            row: 0,
            passage: 0,
            score: 0.5,
        }];
        adjust(&rows, &ask, &vec![true; rows.len()], &mut before);
        assert!(before[0].score > 0.5);
        rows.extend((0..40).map(|i| {
            row(
                Role::Assistant,
                Form::Output,
                8000,
                format!("work-{}", i / 2),
            )
        }));
        let mut after = vec![
            Scored {
                row: 0,
                passage: 0,
                score: 0.5,
            },
            Scored {
                row: 40,
                passage: 0,
                score: 0.5,
            },
        ];
        adjust(&rows, &ask, &vec![true; rows.len()], &mut after);
        assert_eq!(before[0].score.to_bits(), after[0].score.to_bits());
        assert_eq!(after[1].score, 0.5);
    }

    #[test]
    fn excluded_structured_turn_does_not_classify_a_talk_session_as_work() {
        let mut rows = history();
        let before = scores(&rows, &vec![true; rows.len()]);
        rows.push(row(Role::Tool, Form::Output, 100, "shared".into()));
        let mut eligible = vec![true; rows.len()];
        *eligible.last_mut().unwrap() = false;
        let after = scores(&rows, &eligible);
        assert_eq!(
            before.iter().map(|c| c.score.to_bits()).collect::<Vec<_>>(),
            after.iter().map(|c| c.score.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn structured_histories_reduce_prior() {
        let mut rows = history();
        for row in &mut rows {
            row.turn.parts[0].form = Form::Output;
        }
        let structured = scores(&rows, &vec![true; rows.len()])[0].score;
        assert_eq!(structured, 0.5);
    }

    #[test]
    fn session_partition_does_not_change_prior() {
        let mut rows = history();
        let before = scores(&rows, &vec![true; rows.len()]);
        for (i, row) in rows.iter_mut().enumerate() {
            row.turn.session = (i / 2).to_string();
        }
        let after = scores(&rows, &vec![true; rows.len()]);
        assert_eq!(
            before.iter().map(|c| c.score.to_bits()).collect::<Vec<_>>(),
            after.iter().map(|c| c.score.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn hit_bound_queries_retain_relevance_scores() {
        let rows = history();
        let eligible = vec![true; rows.len()];
        let mut candidates = vec![Scored {
            row: 0,
            passage: 0,
            score: 0.5,
        }];
        let mut ask = Search {
            query: "",
            since_ms: None,
            until_ms: None,
            except: None,
            hits: 1,
            room: 100_000,
        };
        adjust(&rows, &ask, &eligible, &mut candidates);
        assert_eq!(candidates[0].score, 0.5);
        ask.hits = usize::MAX;
        ask.room = 500;
        adjust(&rows, &ask, &eligible, &mut candidates);
        assert!(candidates[0].score > 0.5);
    }

    #[test]
    fn best_passage_form_affects_adjustment() {
        let mut rows = history();
        rows[0].passages[0].form = Form::Output;
        let result = scores(&rows, &vec![true; rows.len()]);
        assert!(result[0].score < result[2].score);
    }
}
