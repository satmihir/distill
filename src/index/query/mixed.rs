//! MaxScore for optional words plus positional clauses. Phrase anchors remain
//! essential, independent of the plain-word cursors, so pruning a word can never
//! hide a document whose phrase contribution would make it competitive.
use super::{frequency, Clause, Posting, Query, Sign, Source, Top};
use crate::index::Dates;

pub(super) fn supports(query: &Query) -> bool {
    query.clauses.iter().all(|c| c.sign == Sign::Optional)
        && query.clauses.iter().any(|c| c.words.len() == 1)
        && query.clauses.iter().any(|c| c.words.len() > 1)
}

struct Term<'a> {
    posting: Posting<'a>,
    weight: f64,
}
struct Phrase<'a> {
    clause: Clause,
    postings: Vec<Posting<'a>>,
    anchor: usize,
    weight: f64,
}
impl Phrase<'_> {
    fn doc(&self) -> u32 {
        self.postings[self.clause.words[self.anchor]].doc()
    }
    fn next_if(&mut self, doc: u32) {
        if self.doc() == doc {
            self.postings[self.clause.words[self.anchor]].next();
        }
    }
}
pub(super) fn scan(
    collector: &mut Top,
    source: Source<'_>,
    query: &Query,
    weights: &[f64],
    dates: Dates,
    ratio: f64,
) {
    let mut word_weights = vec![0.0; query.words.len()];
    let mut phrases = Vec::new();
    for (clause, &weight) in query.clauses.iter().zip(weights) {
        if clause.words.len() == 1 {
            word_weights[clause.words[0]] += weight;
        } else {
            // Each phrase owns cursors independent of plain clauses and other
            // phrases. Repeats within it share a posting cursor, but frequency()
            // gives each occurrence an independent positional iterator.
            let mut remap = vec![usize::MAX; query.words.len()];
            let mut postings = Vec::new();
            let mut dfs = Vec::new();
            let mut words = Vec::with_capacity(clause.words.len());
            for &word in &clause.words {
                if remap[word] == usize::MAX {
                    remap[word] = postings.len();
                    let (posting, df) = source.posting(&query.words[word]);
                    postings.push(posting);
                    dfs.push(df);
                }
                words.push(remap[word]);
            }
            if dfs.iter().any(|&df| df == 0) {
                continue;
            }
            let anchor = words
                .iter()
                .enumerate()
                .min_by_key(|(_, word)| dfs[**word])
                .unwrap()
                .0;
            phrases.push(Phrase {
                clause: Clause {
                    sign: Sign::Optional,
                    words,
                },
                postings,
                anchor,
                weight,
            });
        }
    }
    let mut terms: Vec<_> = word_weights
        .into_iter()
        .enumerate()
        .filter_map(|(w, weight)| {
            if weight == 0.0 {
                return None;
            }
            let (posting, df) = source.posting(&query.words[w]);
            (df != 0).then_some(Term { posting, weight })
        })
        .collect();
    terms.sort_unstable_by(|a, b| a.weight.total_cmp(&b.weight));
    let mut bounds = Vec::with_capacity(terms.len() + 1);
    bounds.push(0.0);
    for term in &terms {
        // Saturation is below one. Pad every prefix addition upward; this
        // covers both summation order and duplicate-word weight aggregation.
        bounds.push((bounds.last().unwrap() + term.weight) * (1.0 + 1e-12));
    }
    let mut pivot = 0;
    let meta = source.meta();
    loop {
        let floor = collector.floor();
        while pivot < terms.len() && bounds[pivot + 1] < floor {
            pivot += 1;
        }
        // Unlike a plain union, exhausting/pruning all plain lists does not
        // finish the search: every phrase anchor is always an essential driver.
        let doc = terms[pivot..]
            .iter()
            .map(|t| t.posting.doc())
            .chain(phrases.iter().map(Phrase::doc))
            .min()
            .unwrap_or(u32::MAX);
        if doc == u32::MAX {
            break;
        }
        let info = &meta[doc as usize];
        if info.dead || info.date < dates.from || info.date > dates.to {
            for term in &mut terms[pivot..] {
                if term.posting.doc() == doc {
                    term.posting.next();
                }
            }
            for phrase in &mut phrases {
                phrase.next_if(doc);
            }
            continue;
        }
        let norm = 0.9 * (0.6 + 0.4 * source.len(doc) as f64 * ratio);
        let mut score = 0.0;
        let mut any = false;
        for term in &mut terms[pivot..] {
            if term.posting.doc() == doc {
                let f = term.posting.freq() as f64;
                score += term.weight * f / (f + norm);
                any = true;
                term.posting.next();
            }
        }
        for phrase in &mut phrases {
            if phrase.doc() != doc {
                continue;
            }
            let f = frequency(
                &phrase.clause,
                phrase.anchor,
                &mut phrase.postings,
                doc,
                true,
            ) as f64;
            if f != 0.0 {
                score += phrase.weight * f / (f + norm);
                any = true;
            }
            phrase.next_if(doc);
        }
        let mut competitive = true;
        for i in (0..pivot).rev() {
            // Phrases and essential words are fully scored together before
            // this proof. Never combine independently truncated top lists.
            if (score + bounds[i + 1]) * (1.0 + 1e-12) < floor {
                competitive = false;
                break;
            }
            let term = &mut terms[i];
            term.posting.advance(doc);
            if term.posting.doc() == doc {
                let f = term.posting.freq() as f64;
                score += term.weight * f / (f + norm);
                any = true;
            }
        }
        if competitive && any {
            collector.push(doc, score);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{Mem, Segment, View};
    use std::collections::BTreeMap;

    struct Dir(std::path::PathBuf);
    impl Dir {
        fn new() -> Self {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "live-mixed-{}-{}",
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
        let mut w = crate::index::store::Writer::create(&dir.0).unwrap();
        for (id, meta) in mem.ids.iter().zip(&mem.meta) {
            w.doc(id, meta.len).unwrap();
        }
        for (term, pairs) in mem.terms.iter().collect::<BTreeMap<_, _>>() {
            w.begin_term(term).unwrap();
            let mut at = 0;
            while at < pairs.len() {
                let doc = pairs[at].0;
                let end = at + pairs[at..].partition_point(|p| p.0 == doc);
                let pos: Vec<_> = pairs[at..end].iter().map(|p| p.1).collect();
                w.posting(doc, &pos).unwrap();
                at = end;
            }
        }
        w.finish().unwrap();
        Segment {
            reader: crate::index::store::Reader::open(&dir.0).unwrap(),
            meta: mem.meta.clone(),
            deleted: mem.deleted,
            generation: 0,
        }
    }
    fn compare(view: View<'_>, text: &str, dates: Dates) {
        let q = Query::compile(crate::index::query::parse(text).unwrap());
        assert!(supports(&q), "{text}");
        // An absent exclusion forces the independent general evaluator while
        // changing neither membership nor positive-clause scores.
        let fallback = Query::compile(
            crate::index::query::parse(&format!("{text} -qzxvvnotpresentanywhere")).unwrap(),
        );
        let expected = super::super::top(view, &fallback, usize::MAX, dates).unwrap();
        let tolerance = super::super::weights(view, &q).iter().sum::<f64>() as f32 * 1e-6;
        for k in [0, 1, 10, 63, 64, 65, usize::MAX] {
            let got = super::super::top(view, &q, k, dates).unwrap();
            assert_eq!(got.len(), expected.len().min(k), "{text} {k}");
            let mut seen = std::collections::HashSet::new();
            for (rank, hit) in got.iter().enumerate() {
                assert!(seen.insert(&hit.id));
                let want = expected.iter().find(|h| h.id == hit.id).unwrap();
                assert_eq!(hit.date, want.date);
                assert!(
                    (hit.score - want.score).abs() <= tolerance,
                    "{text}: {hit:?} != {want:?}"
                );
                assert!(
                    (hit.score - expected[rank].score).abs() <= tolerance,
                    "{text} {k}: rank {rank}"
                );
            }
        }
    }

    #[test]
    fn late_joint_winner_survives_pruning_all_plain_drivers() {
        let mut mem = Mem::default();
        mem.push("word-winner", &"a ".repeat(10), 0);
        mem.push("phrase-winner", &"b c ".repeat(10), 1);
        mem.push("joint-winner", "a b c", 2);
        let view = View {
            segments: &[],
            mem: &mem,
            nonempty: 3,
            stats: crate::index::Stats {
                documents: 3,
                words: 33,
            },
        };
        let q = Query::compile(crate::index::query::parse("a \"b c\"").unwrap());
        let hits = super::super::top(view, &q, 1, Dates::ALL).unwrap();
        assert_eq!(hits[0].id, "joint-winner");
        compare(view, "a \"b c\"", Dates::ALL);
        compare(view, "a \"b c\"", Dates { from: 0, to: 1 });
    }

    #[test]
    fn mixed_maxscore_matches_general_with_independent_phrase_and_word_cursors() {
        let mut seed = 19376u64;
        fn next(seed: &mut u64, n: usize) -> usize {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (*seed >> 32) as usize % n
        }
        let vocab = ["a", "b", "c", "d", "running", "runs", "İ", "café"];
        let mut memories = [Mem::default(), Mem::default(), Mem::default()];
        for i in 0..267 {
            let text = if i % 43 == 0 {
                String::new()
            } else if i == 80 {
                format!("{} b a", "a ".repeat(70000))
            } else if i % 5 == 0 {
                "a a a b running runs café".into()
            } else {
                (0..next(&mut seed, 70) + 1)
                    .map(|_| vocab[next(&mut seed, vocab.len())])
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let mem = &mut memories[i / 89];
            let date = match i {
                1 => i64::MIN,
                266 => i64::MAX,
                _ => (i as i64 % 21) - 10,
            };
            let d = mem.push(&format!("id-{i}"), &text, date) as usize;
            mem.meta[d].dead = i % 11 == 0;
            mem.deleted += usize::from(mem.meta[d].dead);
        }
        let dirs = [Dir::new(), Dir::new()];
        let segments = [disk(&dirs[0], &memories[0]), disk(&dirs[1], &memories[1])];
        let mem = &memories[2];
        let mut words = 0u64;
        let mut nonempty = 0;
        let mut docs = 0;
        for m in segments
            .iter()
            .flat_map(|s| &s.meta)
            .chain(&mem.meta)
            .filter(|m| !m.dead)
        {
            words += m.len as u64;
            nonempty += u64::from(m.len > 0);
            docs += 1;
        }
        let view = View {
            segments: &segments,
            mem,
            nonempty,
            stats: crate::index::Stats {
                documents: docs,
                words,
            },
        };
        for text in [
            "a \"a a\"",
            "a a \"a a\" \"a a a\"",
            "b \"a b\" \"b a\"",
            "a b \"b a\" \"a b\" \"a b\"",
            "running runs \"running runs\"",
            "İ café \"İ café\" \"café a\"",
            "absent \"a a\"",
            "a \"absent a\"",
            "absent \"never here\"",
            "a-b b-a a",
            "b \"a a a a a\"",
        ] {
            for dates in [
                Dates::ALL,
                Dates { from: -3, to: 3 },
                Dates {
                    from: i64::MIN,
                    to: i64::MIN,
                },
                Dates {
                    from: i64::MAX,
                    to: i64::MAX,
                },
                Dates { from: 3, to: -3 },
            ] {
                compare(view, text, dates);
            }
        }
        for _ in 0..45 {
            let mut text = vocab[next(&mut seed, vocab.len())].to_owned();
            for _ in 0..1 + next(&mut seed, 4) {
                text.push_str(" \"");
                for j in 0..1 + next(&mut seed, 5) {
                    if j > 0 {
                        text.push(' ');
                    }
                    text.push_str(vocab[next(&mut seed, vocab.len())]);
                }
                // Ensure the generated query has at least one phrase.
                text.push_str(" a\"");
            }
            compare(
                view,
                &text,
                if next(&mut seed, 2) == 0 {
                    Dates::ALL
                } else {
                    Dates { from: -2, to: 4 }
                },
            );
        }
    }
}
