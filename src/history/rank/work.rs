use crate::history::{Entry, Form, Scored};

/// Temper repetitive tool outputs in histories containing structured work.
pub(super) fn adjust(rows: &[Entry], eligible: &[bool], candidates: &mut [Scored]) {
    let mut count = 0usize;
    let mut structured = 0usize;
    for (row, allowed) in rows.iter().zip(eligible) {
        if !allowed {
            continue;
        }
        count += 1;
        if row
            .turn
            .parts
            .iter()
            .any(|part| !matches!(part.form, Form::Said))
        {
            structured += 1;
        }
    }
    if count == 0 {
        return;
    }
    let share = structured as f32 / count as f32;
    for candidate in candidates {
        if matches!(
            rows[candidate.row].passages[candidate.passage].form,
            Form::Output
        ) {
            candidate.score *= 1.0 - 0.15 * share;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Part, Passage, Role, Turn};

    fn row(form: Form, passage_form: Form) -> Entry {
        let text = "example".to_string();
        Entry {
            turn: Turn {
                id: String::new(),
                session: "s".into(),
                role: Role::Tool,
                at_ms: 0,
                parts: vec![Part {
                    form,
                    text: text.clone(),
                }],
            },
            text,
            passages: vec![Passage {
                start: 0,
                end: 7,
                form: passage_form,
                vector: vec![],
            }],
        }
    }

    fn candidate(row: usize) -> Scored {
        Scored {
            row,
            passage: 0,
            score: 1.0,
        }
    }

    #[test]
    fn plain_history_is_unmodified_even_with_output_passage() {
        let rows = vec![row(Form::Said, Form::Output)];
        let mut candidates = [candidate(0)];
        adjust(&rows, &[true], &mut candidates);
        assert_eq!(candidates[0].score, 1.0);
    }

    #[test]
    fn weight_follows_best_passage_and_eligible_history() {
        let rows = vec![
            row(Form::Output, Form::Output),
            row(Form::Said, Form::Said),
            row(Form::Output, Form::Said),
        ];
        let mut candidates = [candidate(0), candidate(1), candidate(2)];
        adjust(&rows, &[true, true, false], &mut candidates);
        assert!((candidates[0].score - 0.925).abs() < 0.00001);
        assert_eq!(candidates[1].score, 1.0);
        assert_eq!(candidates[2].score, 1.0);
        let mut without_excluded = [candidate(0)];
        adjust(&rows[..2], &[true, true], &mut without_excluded);
        assert_eq!(without_excluded[0].score, candidates[0].score);
    }

    #[test]
    fn high_relevance_output_can_still_win() {
        let rows = vec![row(Form::Output, Form::Output), row(Form::Said, Form::Said)];
        let mut candidates = [
            candidate(0),
            Scored {
                score: 0.5,
                ..candidate(1)
            },
        ];
        adjust(&rows, &[true, true], &mut candidates);
        assert!(candidates[0].score > candidates[1].score);
    }
}
