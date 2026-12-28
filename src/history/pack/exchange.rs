//! Find the turns that frame a turn of agent work.

use crate::history::{Entry, Form, Role};

/// The rows worth reading beside a turn, in the order they were said: the prompt that opened its
/// exchange, the assistant's last spoken answer in it, and the prompt that followed. An exchange
/// without tool activity gives none. Rows of a session are taken to be in the order they were said.
pub(crate) fn around(rows: &[Entry], row: usize) -> Vec<usize> {
    let session = rows[row].turn.session.as_str();
    let same = |i: &usize| rows[*i].turn.session == session;
    let prompt = |i: usize| rows[i].turn.role == Role::User;
    let opening = opening(rows, row);
    let (mut answer, mut next, mut tools) = (None, None, false);
    for i in (opening.map_or(0, |i| i + 1)..rows.len()).filter(same) {
        if prompt(i) {
            next = Some(i);
            break;
        }
        let parts = &rows[i].turn.parts;
        tools |= parts
            .iter()
            .any(|p| matches!(p.form, Form::Call | Form::Output));
        if rows[i].turn.role == Role::Assistant && parts.iter().any(|p| p.form == Form::Said) {
            answer = Some(i);
        }
    }
    if !tools {
        return Vec::new();
    }
    [opening, answer, next]
        .into_iter()
        .flatten()
        .filter(|&i| i != row)
        .collect()
}

/// The row of the prompt that opened a turn's exchange, which is the turn itself if it is a prompt.
pub(crate) fn opening(rows: &[Entry], row: usize) -> Option<usize> {
    let session = rows[row].turn.session.as_str();
    (0..=row)
        .rev()
        .filter(|&i| rows[i].turn.session == session)
        .find(|&i| rows[i].turn.role == Role::User)
}

#[cfg(test)]
mod tests {
    use super::around;
    use crate::history::{Entry, Form, Part, Role, Turn};

    fn entry(session: &str, role: Role, form: Form) -> Entry {
        let part = Part {
            form,
            text: "x".into(),
        };
        Entry {
            turn: Turn {
                id: String::new(),
                session: session.into(),
                role,
                at_ms: 0,
                parts: vec![part],
            },
            text: "x".into(),
            passages: Vec::new(),
        }
    }

    #[test]
    fn a_tool_turn_is_framed_by_its_prompt_the_last_answer_and_the_next_prompt() {
        let rows = vec![
            entry("a", Role::User, Form::Said),
            entry("b", Role::User, Form::Said),
            entry("a", Role::Assistant, Form::Said),
            entry("a", Role::Assistant, Form::Call),
            entry("a", Role::Tool, Form::Output),
            entry("a", Role::Assistant, Form::Said),
            entry("b", Role::Assistant, Form::Said),
            entry("a", Role::User, Form::Said),
            entry("a", Role::Assistant, Form::Said),
        ];
        assert_eq!(around(&rows, 4), [0, 5, 7]);
        assert_eq!(around(&rows, 5), [0, 7]);
        assert_eq!(around(&rows, 0), [5, 7]);
        assert!(around(&rows, 6).is_empty());
        assert!(around(&rows, 8).is_empty());
    }
}
