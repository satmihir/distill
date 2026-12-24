use crate::history::{Found, Role, Turn};

/// Candidate is a turn that has words of the query. The scores are the index's, 0 for no words.
pub(crate) struct Candidate {
    pub turn: Turn,
    pub words: f32,
    /// before and after are the scores of the turns next to this one in its session.
    pub before: f32,
    pub after: f32,
}

/// Order ranks candidates by their words and by three things words do not say: whether the turns
/// around them match too, whose words are asked for, and what a turn costs to read.
pub(crate) fn order(query: &str, candidates: Vec<Candidate>) -> Vec<Found> {
    let sought = if asks_for_reply(query) {
        Role::Assistant
    } else {
        Role::User
    };
    let mut found: Vec<Found> = candidates
        .into_iter()
        .map(|candidate| {
            // A reply repeats the subject of the short statement it answers.
            let mut score = candidate.words + 0.5 * candidate.before.max(candidate.after);
            if candidate.turn.role == sought {
                score *= 2.0;
            }
            // Short turns leave room for more, but a word or two is not worth a bonus.
            let tokens = candidate.turn.text.len() as f32 / 4.0;
            score *= (150.0 / (50.0 + tokens)).powf(0.25);
            Found {
                turn: candidate.turn,
                score,
            }
        })
        .collect();
    found.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.turn.at_ms.cmp(&a.turn.at_ms))
            .then_with(|| a.turn.id.cmp(&b.turn.id))
    });
    found
}

/// Asks_for_reply tells "what did you recommend?" from "what do you recommend?".
fn asks_for_reply(query: &str) -> bool {
    let query = query.to_lowercase();
    let words: Vec<&str> = words(&query).collect();
    words.windows(2).any(|pair| match pair {
        ["did" | "had", "you"] => true,
        ["you", said] => [
            "said",
            "suggested",
            "recommended",
            "told",
            "mentioned",
            "advised",
            "explained",
            "gave",
            "wrote",
            "provided",
            "listed",
        ]
        .contains(said),
        ["your", _] => words
            .iter()
            .any(|w| ["was", "were", "earlier", "previous"].contains(w)),
        _ => false,
    })
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
}
