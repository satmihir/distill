use crate::history::{Found, Role, Turn};

/// Candidate is a turn that has words of the query or is near it in meaning. The scores are the
/// index's, 0 for no words.
pub(crate) struct Candidate {
    pub turn: Turn,
    pub words: f32,
    /// before and after are the scores of the turns next to this one in its session.
    pub before: f32,
    pub after: f32,
    /// nearness is the cosine between the turn's vector and the query's, if the turn has one.
    pub nearness: Option<f32>,
}

/// By_words ranks candidates by their words and by three things words do not say: whether the turns
/// around them match too, whose words are asked for, and what a turn costs to read.
pub(crate) fn by_words(query: &str, candidates: Vec<Candidate>) -> Vec<Found> {
    let sought = sought(query);
    order(candidates, |candidate| {
        // A reply repeats the subject of the short statement it answers.
        let score = candidate.words + 0.5 * candidate.before.max(candidate.after);
        let role = if candidate.turn.role == sought {
            2.0
        } else {
            1.0
        };
        score * role * brevity(&candidate.turn).powf(0.25)
    })
}

/// By_meaning ranks candidates by nearness first and words second, each as a share of the best.
/// `least` and `most` are the nearness of the farthest and the nearest turn of all.
pub(crate) fn by_meaning(
    query: &str,
    candidates: Vec<Candidate>,
    least: f32,
    most: f32,
) -> Vec<Found> {
    let sought = sought(query);
    let share = |x: f32, of: f32| if of > 0.0 { x / of } else { 0.0 };
    let best = candidates.iter().map(|c| c.words).fold(0.0, f32::max);
    order(candidates, |candidate| {
        let nearness = candidate.nearness.unwrap_or(least);
        let score =
            0.3 * share(candidate.words, best) + 0.7 * share(nearness - least, most - least);
        let role = if candidate.turn.role == sought {
            1.5
        } else {
            1.0
        };
        score * role * brevity(&candidate.turn).powf(0.15)
    })
}

fn order(candidates: Vec<Candidate>, score: impl Fn(&Candidate) -> f32) -> Vec<Found> {
    let scored = candidates.into_iter().map(|candidate| Found {
        score: score(&candidate),
        turn: candidate.turn,
    });
    let mut found: Vec<Found> = scored.collect();
    found.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.turn.at_ms.cmp(&a.turn.at_ms))
            .then_with(|| a.turn.id.cmp(&b.turn.id))
    });
    found
}

/// Brevity is higher for short turns, which leave room for more. A word or two is not worth a bonus.
fn brevity(turn: &Turn) -> f32 {
    let tokens = turn.text.len() as f32 / 4.0;
    150.0 / (50.0 + tokens)
}

/// Sought is whose words a query asks for.
fn sought(query: &str) -> Role {
    if asks_for_reply(query) {
        Role::Assistant
    } else {
        Role::User
    }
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
