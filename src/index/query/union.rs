//! Score optional-word unions from resolved postings, using streaming sparse unions
//! or dense/MaxScore traversal. No query state survives this call.
mod date;
mod pruned;
use super::parse::Query;
use super::posting::{Posting, Source};
use super::Sign;
use crate::index::Dates;

pub(super) fn weights(query: &Query, clauses: &[f64]) -> Option<Vec<f64>> {
    if !query
        .clauses
        .iter()
        .all(|c| c.sign == Sign::Optional && c.words.len() == 1)
    {
        return None;
    }
    let mut words = vec![0.0; query.words.len()];
    for (clause, &weight) in query.clauses.iter().zip(clauses) {
        words[clause.words[0]] += weight;
    }
    Some(words)
}

/// Sparse sources reuse the resolved postings rather than repeating term lookup
/// and the general clause planner. Dense sources use MaxScore or accumulation.
pub(super) fn scan(
    collector: &mut super::eval::Top,
    source: Source<'_>,
    query: &Query,
    weights: &[f64],
    dates: Dates,
    ratio: f64,
    k: usize,
) -> bool {
    let meta = source.meta();
    if meta.is_empty() {
        return true;
    }
    let mut postings: Vec<_> = query
        .words
        .iter()
        .map(|word| source.posting(word))
        .collect();
    if postings.len() == 1 {
        let posting = postings.into_iter().next().unwrap().0;
        walk(posting, |doc, freq| {
            let info = &meta[doc as usize];
            if !info.dead && info.date >= dates.from && info.date <= dates.to {
                let f = freq as f64;
                let norm = 0.9 * (0.6 + 0.4 * source.len(doc) as f64 * ratio);
                collector.push(doc, weights[0] * f / (f + norm));
            }
        });
        return true;
    }
    let occurrences: u64 = postings.iter().map(|(_, df)| df).sum();
    // A dense score array pays for itself only when there are enough postings to amortize
    // initializing it; rare unions retain the streaming evaluator's bounded scratch space.
    if occurrences < (meta.len() as u64 / 8).max(64) {
        // Keep genuinely short lists on the allocation-free streaming path.
        // Once there is at least two decoded blocks of work, a small-k sparse
        // union may also profit from a competitive cutoff, regardless of its
        // density relative to the whole source.
        if k <= 64 && occurrences >= 64 {
            sparse::<true>(collector, source, postings, weights, dates, ratio);
        } else {
            sparse::<false>(collector, source, postings, weights, dates, ratio);
        }
        return true;
    }
    if dates != Dates::ALL
        && date::scan(
            collector,
            source,
            &mut postings,
            weights,
            dates,
            ratio,
            occurrences,
        )
    {
        return true;
    }
    if k <= 64 {
        pruned::scan(collector, source, postings, weights, dates, ratio);
        return true;
    }
    let mut scores = vec![0.0; meta.len()];
    let mut touched = Vec::new();
    for ((posting, _), &weight) in postings.into_iter().zip(weights) {
        walk(posting, |doc, freq| {
            let info = &meta[doc as usize];
            if !info.dead && info.date >= dates.from && info.date <= dates.to {
                let score = &mut scores[doc as usize];
                if *score == 0.0 {
                    touched.push(doc);
                }
                let f = freq as f64;
                let norm = 0.9 * (0.6 + 0.4 * source.len(doc) as f64 * ratio);
                *score += weight * f / (f + norm);
            }
        });
    }
    for doc in touched {
        collector.push(doc, scores[doc as usize]);
    }
    true
}

fn sparse<const COMPETITIVE: bool>(
    collector: &mut super::eval::Top,
    source: Source<'_>,
    mut postings: Vec<(Posting<'_>, u64)>,
    weights: &[f64],
    dates: Dates,
    ratio: f64,
) {
    let meta = source.meta();
    // Do not pay MaxScore's sorting/setup unless the shared eligible-hit floor
    // can actually make at least one nonempty list nonessential. This may hold
    // on entry (earlier sources) or become true while streaming this source.
    let cheapest_bound = if COMPETITIVE {
        postings
            .iter()
            .zip(weights)
            .filter(|((_, df), _)| *df != 0)
            .map(|(_, &w)| w * (1.0 + 1e-12))
            .fold(f64::INFINITY, f64::min)
    } else {
        f64::INFINITY
    };
    loop {
        if COMPETITIVE && collector.floor() > cheapest_bound {
            // Cursors already point beyond every scored document. Continue
            // them in MaxScore with the same heap, never replaying a match.
            pruned::scan(collector, source, postings, weights, dates, ratio);
            return;
        }
        let doc = postings
            .iter()
            .map(|(p, _)| p.doc())
            .min()
            .unwrap_or(u32::MAX);
        if doc == u32::MAX {
            break;
        }
        let info = &meta[doc as usize];
        let live = !info.dead && info.date >= dates.from && info.date <= dates.to;
        let norm = if live {
            0.9 * (0.6 + 0.4 * source.len(doc) as f64 * ratio)
        } else {
            0.0
        };
        let mut score = 0.0;
        for ((posting, _), &weight) in postings.iter_mut().zip(weights) {
            if posting.doc() == doc {
                if live {
                    let f = posting.freq() as f64;
                    score += weight * f / (f + norm);
                }
                posting.next();
            }
        }
        if live {
            collector.push(doc, score);
        }
    }
}

// Process immutable document/frequency blocks without a tagged iterator branch per posting.
fn walk(posting: Posting<'_>, mut visit: impl FnMut(u32, u32)) {
    match posting {
        Posting::Disk(mut cursor) => {
            while cursor.doc() != u32::MAX {
                let (docs, freqs) = cursor.block();
                let count = docs.len();
                for (&doc, &freq) in docs.iter().zip(freqs) {
                    visit(doc, freq);
                }
                cursor.consume(count);
            }
        }
        mut posting => {
            while posting.doc() != u32::MAX {
                visit(posting.doc(), posting.freq());
                posting.next();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Queries;
    use crate::index::{Dates, Stats};
    use crate::index::{Mem, View};
    use std::collections::BTreeSet;

    #[test]
    fn unions_match_general_scoring_with_deletes_dates_duplicates_and_all_k() {
        let mut mem = Mem::default();
        for doc in 0..512 {
            let mut text = String::new();
            for word in 0..6 {
                let frequency = match word {
                    0 => 1 + doc % 5,
                    1 => {
                        if doc % 2 == 0 {
                            1 + doc % 100
                        } else {
                            0
                        }
                    }
                    _ => {
                        if doc % (word * 3 + 1) == 0 {
                            word
                        } else {
                            0
                        }
                    }
                };
                for _ in 0..frequency {
                    text.push_str(&format!("w{word} "));
                }
            }
            if doc % 3 == 0 {
                text.push_str("running run running ");
            }
            let date = match doc % 5 {
                0 => i64::MIN,
                1 => i64::MAX,
                n => n as i64 - 3,
            };
            mem.push(&format!("doc-{doc}"), &text, date);
        }
        mem.push("empty", "", 0);
        for (doc, meta) in mem.meta.iter_mut().enumerate() {
            if doc % 17 == 0 {
                meta.dead = true;
                mem.deleted += 1;
            }
        }
        let stats = Stats {
            documents: mem.meta.iter().filter(|m| !m.dead).count() as u64,
            words: mem
                .meta
                .iter()
                .filter(|m| !m.dead)
                .map(|m| m.len as u64)
                .sum(),
        };
        let view = View {
            segments: &[],
            mem: &mem,
            stats,
            nonempty: mem.meta.iter().filter(|m| !m.dead && m.len != 0).count() as u64,
        };
        let mut queries = Queries::default();
        for query in [
            "w0",
            "w0 w0 w1",
            "w0 w1 w2 w3 w4 w5",
            "w3 w4 w5",
            "w0 absent",
            "running run w0",
        ] {
            for dates in [
                Dates::ALL,
                Dates { from: -1, to: 1 },
                Dates {
                    from: i64::MIN,
                    to: i64::MIN,
                },
                Dates {
                    from: i64::MAX,
                    to: i64::MAX,
                },
                Dates { from: 1, to: -1 },
            ] {
                // A nonexistent excluded word forces the pre-existing general evaluator
                // without changing either membership or the scoring statistics.
                let expected = queries
                    .top(view, &format!("{query} -missing"), usize::MAX, dates)
                    .unwrap();
                for k in [0, 1, 7, 64, 65, 100, usize::MAX] {
                    let got = queries.top(view, query, k, dates).unwrap();
                    assert_eq!(
                        got.len(),
                        k.min(expected.len()),
                        "{query}, {dates:?}, k={k}"
                    );
                    let mut ids = BTreeSet::new();
                    for (hit, rank) in got.iter().zip(&expected) {
                        assert!(ids.insert(&hit.id));
                        let exact = expected.iter().find(|other| other.id == hit.id).unwrap();
                        assert_eq!(hit.date, exact.date);
                        assert!(
                            (hit.score - exact.score).abs() < 1e-6,
                            "{query}: {hit:?} != {exact:?}"
                        );
                        assert!(
                            (hit.score - rank.score).abs() < 1e-6,
                            "{query}: rank {hit:?} != {rank:?}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod sparse_tests {
    use super::super::Queries;
    use crate::index::{Dates, Stats};
    use crate::index::{Mem, Segment, View};
    use std::collections::{BTreeMap, HashSet};

    struct Dir(std::path::PathBuf);
    impl Dir {
        fn new() -> Self {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "live-sparse-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }
    fn disk(dir: &Dir, mem: &Mem) -> Segment {
        let mut writer = crate::index::store::Writer::create(&dir.0).unwrap();
        for (id, meta) in mem.ids.iter().zip(&mem.meta) {
            writer.doc(id, meta.len).unwrap();
        }
        for (word, pairs) in mem.terms.iter().collect::<BTreeMap<_, _>>() {
            writer.begin_term(word).unwrap();
            let mut at = 0;
            while at < pairs.len() {
                let doc = pairs[at].0;
                let end = at + pairs[at..].partition_point(|p| p.0 == doc);
                let positions: Vec<_> = pairs[at..end].iter().map(|p| p.1).collect();
                writer.posting(doc, &positions).unwrap();
                at = end;
            }
        }
        writer.finish().unwrap();
        Segment {
            reader: crate::index::store::Reader::open(&dir.0).unwrap(),
            meta: mem.meta.clone(),
            deleted: mem.deleted,
            generation: 0,
        }
    }
    fn memory(source: usize, n: usize, rare_at: usize) -> Mem {
        let mut mem = Mem::default();
        for doc in 0..n {
            let mut text = "padding ".repeat(10 + doc % 9);
            if doc % 12 == 0 {
                text.push_str(&"project ".repeat(1 + doc % 4));
            }
            if (rare_at..rare_at + 12).contains(&doc) {
                text.push_str(&"ticket ".repeat(1 + doc % 20));
            }
            if doc % 101 == 0 {
                text.push_str("running runs");
            }
            let date = match doc {
                1 => i64::MIN,
                2 => i64::MAX,
                _ => (doc * 13 % 23) as i64 - 11,
            };
            let d = mem.push(&format!("s{source}-d{doc}"), &text, date) as usize;
            mem.meta[d].dead = doc % 19 == 0;
            mem.deleted += usize::from(mem.meta[d].dead);
        }
        mem
    }
    fn compare(view: View<'_>, query: &str, dates: Dates) {
        let mut queries = Queries::default();
        let expected = queries
            .top(view, &format!("{query} -qzxnotpresent"), usize::MAX, dates)
            .unwrap();
        for k in [0, 1, 10, 63, 64, 65, usize::MAX] {
            let got = queries.top(view, query, k, dates).unwrap();
            assert_eq!(got.len(), expected.len().min(k), "{query} {dates:?} {k}");
            let mut seen = HashSet::new();
            for (hit, rank) in got.iter().zip(&expected) {
                assert!(seen.insert(&hit.id));
                let exact = expected.iter().find(|h| h.id == hit.id).unwrap();
                assert_eq!(hit.date, exact.date);
                assert!(
                    (hit.score - exact.score).abs() < 1e-5,
                    "{query} {hit:?} != {exact:?}"
                );
                assert!(
                    (hit.score - rank.score).abs() < 1e-5,
                    "{query} {hit:?} != rank {rank:?}"
                );
            }
        }
    }
    #[test]
    fn sparse_cutoffs_preserve_eligibility_and_resume_cursors_across_sources() {
        let memories = [
            memory(0, 2050, 0),
            memory(1, 4099, 2000),
            memory(2, 1025, 900),
        ];
        let dirs = [Dir::new(), Dir::new()];
        let mut segments = vec![disk(&dirs[0], &memories[0]), disk(&dirs[1], &memories[1])];
        let mem = &memories[2];
        for phase in 0..3 {
            if phase == 1 {
                // The high-score first-source rare matches must never set the
                // shared cutoff once deleted; later sources still compete.
                for meta in &mut segments[0].meta[..12] {
                    meta.dead = true;
                }
                segments[0].deleted = segments[0].meta.iter().filter(|m| m.dead).count();
            }
            if phase == 2 {
                segments.reverse();
            }
            let live: Vec<_> = segments
                .iter()
                .flat_map(|s| &s.meta)
                .chain(&mem.meta)
                .filter(|m| !m.dead)
                .collect();
            let view = View {
                segments: &segments,
                mem,
                nonempty: live.iter().filter(|m| m.len > 0).count() as u64,
                stats: Stats {
                    documents: live.len() as u64,
                    words: live.iter().map(|m| m.len as u64).sum(),
                },
            };
            for query in [
                "project ticket",
                "project project ticket",
                "project ticket absent",
                "running runs project",
                "ticket absent",
                "running absent",
                "absent anotherabsent",
            ] {
                for dates in [
                    Dates::ALL,
                    Dates { from: -2, to: 3 },
                    Dates {
                        from: i64::MIN,
                        to: i64::MIN,
                    },
                    Dates {
                        from: i64::MAX,
                        to: i64::MAX,
                    },
                    Dates { from: 3, to: -2 },
                ] {
                    compare(view, query, dates);
                }
            }
        }
    }
}
