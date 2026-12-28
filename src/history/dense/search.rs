use super::embed::vectors;
use crate::history::{Embed, Entry, Error};

const PREFIX: &str = "Represent this sentence for searching relevant passages: ";

/// Dot is 0 for vectors of two lengths, which are those of another model or of none.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    // Independent accumulators allow the compiler to vectorize the fixed-width scan.
    let mut sums = [0.0f32; 8];
    let (whole_a, whole_b) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest = whole_a.remainder().iter().zip(whole_b.remainder());
    let rest: f32 = rest.map(|(a, b)| a * b).sum();
    for (a, b) in whole_a.zip(whole_b) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f32>() + rest
}

/// Return a query similarity for every passage, including excluded-row placeholders.
pub(crate) fn scores(
    rows: &[Entry],
    eligible: &[bool],
    query: &str,
    embed: Embed,
) -> Result<Vec<f32>, Error> {
    let count = rows.iter().map(|r| r.passages.len()).sum();
    if query.trim().is_empty()
        || !rows
            .iter()
            .enumerate()
            .any(|(i, r)| eligible.get(i).copied().unwrap_or(false) && !r.passages.is_empty())
    {
        return Ok(vec![0.0; count]);
    }
    let instructed = format!("{PREFIX}{query}");
    let q = vectors(embed, &[query, &instructed])?;
    let mean: Vec<f32> = q[0].iter().zip(&q[1]).map(|(a, b)| (a + b) * 0.5).collect();
    Ok(rows
        .iter()
        .enumerate()
        .flat_map(|(i, row)| {
            row.passages.iter().map({
                let mean = &mean;
                move |p| {
                    if eligible.get(i).copied().unwrap_or(false) {
                        dot(&p.vector, mean)
                    } else {
                        0.0
                    }
                }
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Form, Part, Role, Turn};
    #[test]
    fn query_mean_filter_and_no_work() {
        let t = Turn {
            id: "1".into(),
            session: "s".into(),
            role: Role::User,
            at_ms: 0,
            parts: vec![Part {
                form: Form::Said,
                text: "text".into(),
            }],
        };
        let rows =
            super::super::prepare(&[&t, &t], &mut |x| vec![vec![1.0; 384]; x.len()]).unwrap();
        let mut calls = 0;
        let mut model = |x: &[&str]| {
            calls += 1;
            assert_eq!(x.len(), 2);
            assert_eq!(x[0], "q");
            assert!(x[1].starts_with(PREFIX));
            vec![vec![1.0; 384], vec![0.0; 384]]
        };
        let result = scores(&rows, &[true, false], "q", &mut model).unwrap();
        assert!((result[0] - 0.5).abs() < 0.0001);
        assert_eq!(result[1], 0.0);
        assert_eq!(calls, 1);
        let mut fail = |_: &[&str]| -> Vec<Vec<f32>> { panic!("unexpected call") };
        assert_eq!(
            scores(&rows, &[false, false], "q", &mut fail).unwrap(),
            vec![0.0; 2]
        );
        assert_eq!(
            scores(&rows, &[true, true], " ", &mut fail).unwrap(),
            vec![0.0; 2]
        );
        assert!(scores(&rows, &[true, true], "q", &mut |_| vec![]).is_err());
    }
}

#[cfg(test)]
mod timing {
    #[test]
    #[ignore]
    fn scan_80000() {
        use crate::history::{Entry, Form, Passage, Role, Turn};
        let row = Entry {
            turn: Turn {
                id: String::new(),
                session: String::new(),
                role: Role::Tool,
                at_ms: 0,
                parts: vec![],
            },
            text: String::new(),
            passages: (0..80000)
                .map(|_| Passage {
                    start: 0,
                    end: 0,
                    form: Form::Output,
                    vector: vec![1.0 / (384f32).sqrt(); 384],
                })
                .collect(),
        };
        let mut times = Vec::new();
        for _ in 0..10 {
            let start = std::time::Instant::now();
            let result = super::scores(std::slice::from_ref(&row), &[true], "query", &mut |x| {
                vec![vec![1.0; 384]; x.len()]
            })
            .unwrap();
            std::hint::black_box(result);
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        println!("80k scan ms: {times:?}");
    }
}
