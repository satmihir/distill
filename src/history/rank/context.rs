use std::collections::HashMap;

use crate::history::{Entry, Scored};

/// Shares a modest amount of relevance between turns of the same session.
pub(super) fn adjust(rows: &[Entry], eligible: &[bool], candidates: &mut [Scored]) {
    // Keep the two best original scores so that no turn supplies its own context.
    // The map is only looked up, never iterated, so its randomized order cannot affect results.
    let mut best: HashMap<&str, (f32, usize, f32)> = HashMap::new();
    for c in candidates.iter() {
        if !eligible.get(c.row).copied().unwrap_or(false) || !c.score.is_finite() {
            continue;
        }
        let top = best
            .entry(&rows[c.row].turn.session)
            .or_insert((0.0, usize::MAX, 0.0));
        if c.score > top.0 {
            *top = (c.score, c.row, top.0);
        } else if c.score > top.2 {
            top.2 = c.score;
        }
    }
    for c in candidates.iter_mut() {
        if !eligible.get(c.row).copied().unwrap_or(false) || !c.score.is_finite() {
            continue;
        }
        let &(first, row, second) = &best[rows[c.row].turn.session.as_str()];
        let other = if row == c.row { second } else { first };
        c.score += (0.05 / 0.95) * other;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Role, Turn};

    fn entry(session: &str) -> Entry {
        Entry {
            turn: Turn {
                id: String::new(),
                session: session.into(),
                role: Role::User,
                at_ms: 0,
                parts: vec![],
            },
            text: String::new(),
            passages: vec![],
        }
    }

    #[test]
    fn only_other_eligible_turns_supply_context() {
        let rows = vec![entry("a"), entry("a"), entry("a"), entry("b")];
        let mut candidates: Vec<_> = [0.8, 0.4, 1.0, 0.3]
            .into_iter()
            .enumerate()
            .map(|(row, score)| Scored {
                row,
                passage: 0,
                score,
            })
            .collect();
        adjust(&rows, &[true, true, false, true], &mut candidates);
        assert!((candidates[0].score - (0.8 + (0.05 / 0.95) * 0.4)).abs() < 1e-6);
        assert!((candidates[1].score - (0.4 + (0.05 / 0.95) * 0.8)).abs() < 1e-6);
        assert_eq!(candidates[2].score, 1.0);
        assert!((candidates[3].score - 0.3).abs() < 1e-6);
    }

    #[test]
    fn equal_best_scores_are_context_for_each_other() {
        let rows = vec![entry("a"), entry("a")];
        let mut candidates = vec![
            Scored {
                row: 0,
                passage: 0,
                score: 0.5,
            },
            Scored {
                row: 1,
                passage: 0,
                score: 0.5,
            },
        ];
        adjust(&rows, &[true, true], &mut candidates);
        assert!((candidates[0].score - (0.5 + (0.05 / 0.95) * 0.5)).abs() < 1e-6);
        assert!((candidates[1].score - (0.5 + (0.05 / 0.95) * 0.5)).abs() < 1e-6);
    }
}
