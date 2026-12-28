use super::cut;
use crate::history::{Embed, Entry, Error, Passage, Turn};

const BATCH: usize = 128;

/// Validate and normalize the caller's embeddings for a batch of texts. Empty ones stay empty:
/// they say the caller has no model.
pub(super) fn vectors(embed: Embed, texts: &[&str]) -> Result<Vec<Vec<f32>>, Error> {
    let mut result = embed(texts);
    let length = result.first().map_or(0, Vec::len);
    if result.len() != texts.len()
        || result
            .iter()
            .any(|v| v.len() != length || v.iter().any(|x| !x.is_finite()))
    {
        return Err(Error::Model(
            "the embedding model gave no usable vectors".into(),
        ));
    }
    for v in &mut result {
        let norm = v
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            for x in v {
                *x = (*x as f64 / norm) as f32;
            }
        }
    }
    Ok(result)
}

/// Embed the passages of each input turn in order.
pub(crate) fn prepare(turns: &[&Turn], embed: Embed) -> Result<Vec<Entry>, Error> {
    let mut rows: Vec<Entry> = turns
        .iter()
        .map(|turn| {
            let text = turn.text();
            let passages = cut::cut(turn, &text)
                .into_iter()
                .map(|c| Passage {
                    start: c.start,
                    end: c.end,
                    form: c.form,
                    vector: Vec::new(),
                })
                .collect();
            Entry {
                turn: (*turn).clone(),
                text,
                passages,
            }
        })
        .collect();
    let positions: Vec<(usize, usize)> = rows
        .iter()
        .enumerate()
        .flat_map(|(i, row)| (0..row.passages.len()).map(move |j| (i, j)))
        .collect();
    for batch in positions.chunks(BATCH) {
        let inputs: Vec<&str> = batch
            .iter()
            .map(|&(i, j)| {
                let p = &rows[i].passages[j];
                &rows[i].text[p.start..p.end]
            })
            .collect();
        let values = vectors(embed, &inputs)?;
        for (&(i, j), vector) in batch.iter().zip(values) {
            rows[i].passages[j].vector = vector;
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Form, Part, Role};
    #[test]
    fn budget_batch_and_validation() {
        let texts = ["x".repeat(60000), "猫".repeat(65000), "a ".repeat(30000)];
        let turns: Vec<Turn> = texts
            .iter()
            .enumerate()
            .map(|(i, text)| Turn {
                id: i.to_string(),
                session: "s".into(),
                role: Role::Tool,
                at_ms: 0,
                parts: vec![Part {
                    form: Form::Output,
                    text: text.clone(),
                }],
            })
            .chain(std::iter::once(Turn {
                id: "tiny".into(),
                session: "s".into(),
                role: Role::User,
                at_ms: 0,
                parts: (0..5000)
                    .map(|_| Part {
                        form: Form::Said,
                        text: "x".into(),
                    })
                    .collect(),
            }))
            .collect();
        let refs: Vec<_> = turns.iter().collect();
        let stored: usize = turns.iter().map(|t| t.text().chars().count()).sum();
        let mut sent = 0;
        let mut calls = 0;
        let rows = prepare(&refs, &mut |batch| {
            calls += 1;
            assert!(batch.len() <= BATCH);
            sent += batch.iter().map(|s| s.chars().count()).sum::<usize>();
            vec![vec![1.; 384]; batch.len()]
        })
        .unwrap();
        assert_eq!(rows.len(), turns.len());
        assert!(calls > 1);
        assert!(sent * 2 <= stored * 3 + 400 * turns.len());
        for bad in 0..3 {
            assert!(prepare(&refs[..1], &mut |b| match bad {
                0 => vec![],
                1 => (0..b.len()).map(|i| vec![0.; 3 + i.min(1)]).collect(),
                _ => vec![vec![f32::NAN; 384]; b.len()],
            })
            .is_err());
        }
    }
}
