use super::*;
use crate::index::{Mem, Meta, Segment};
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Dir(std::path::PathBuf);
impl Dir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "search-live-query-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

#[derive(Clone)]
struct Doc {
    id: String,
    text: String,
    date: i64,
    dead: bool,
}
fn doc(id: &str, text: &str, date: i64, dead: bool) -> Doc {
    Doc {
        id: id.into(),
        text: text.into(),
        date,
        dead,
    }
}
fn memory(docs: &[Doc]) -> Mem {
    let mut mem = Mem::default();
    for d in docs {
        let n = mem.push(&d.id, &d.text, d.date);
        mem.meta[n as usize].dead = d.dead;
        mem.deleted += usize::from(d.dead);
    }
    mem
}
fn segment(dir: &Dir, docs: &[Doc]) -> Segment {
    let mem = memory(docs);
    let mut writer = crate::index::store::Writer::create(&dir.0).unwrap();
    for (id, meta) in mem.ids.iter().zip(&mem.meta) {
        writer.doc(id, meta.len).unwrap();
    }
    let terms: BTreeMap<_, _> = mem.terms.into_iter().collect();
    for (term, pairs) in terms {
        writer.begin_term(&term).unwrap();
        let mut at = 0;
        while at < pairs.len() {
            let n = pairs[at].0;
            let end = at + pairs[at..].partition_point(|p| p.0 == n);
            let positions: Vec<_> = pairs[at..end].iter().map(|p| p.1).collect();
            writer.posting(n, &positions).unwrap();
            at = end;
        }
    }
    writer.finish().unwrap();
    Segment {
        reader: crate::index::store::Reader::open(&dir.0).unwrap(),
        meta: mem.meta,
        deleted: mem.deleted,
        generation: 0,
    }
}
fn view<'a>(segments: &'a [Segment], mem: &'a Mem) -> View<'a> {
    let mut stats = crate::index::Stats {
        documents: 0,
        words: 0,
    };
    let mut nonempty = 0;
    for meta in segments
        .iter()
        .flat_map(|s| s.meta.iter())
        .chain(mem.meta.iter())
        .filter(|m| !m.dead)
    {
        stats.documents += 1;
        stats.words += meta.len as u64;
        nonempty += u64::from(meta.len > 0);
    }
    View {
        segments,
        mem,
        stats,
        nonempty,
    }
}
fn general_count(view: View<'_>, query: &str, dates: Dates) -> Result<u64> {
    let q = parse::Query::compile(parse(query)?);
    Ok(eval::top(view, &q, usize::MAX, dates)?.len() as u64)
}
fn general_top(view: View<'_>, query: &str, k: usize, dates: Dates) -> Result<Vec<Found>> {
    let q = parse::Query::compile(parse(query)?);
    eval::top(view, &q, k, dates)
}

fn model(docs: &[Doc], input: &str, dates: Dates) -> Vec<Found> {
    let clauses = parse(input).unwrap();
    let words: Vec<Vec<String>> = docs
        .iter()
        .map(|d| {
            let mut words = Vec::new();
            crate::index::text::words(&d.text, |w| words.push(crate::index::stem(w)));
            words
        })
        .collect();
    let mut df = BTreeMap::<&str, u64>::new();
    let mut n = 0u64;
    let mut total = 0u64;
    for (d, words) in docs.iter().zip(&words).filter(|(d, _)| !d.dead) {
        let _ = d;
        if words.is_empty() {
            continue;
        }
        n += 1;
        total += words.len() as u64;
        for word in words.iter().collect::<HashSet<_>>() {
            *df.entry(word).or_default() += 1;
        }
    }
    let required = clauses.iter().any(|c| c.sign == Sign::Required);
    let positive = clauses.iter().any(|c| c.sign != Sign::Excluded);
    let mut out = Vec::new();
    for (d, words) in docs.iter().zip(&words) {
        if d.dead || d.date < dates.from || d.date > dates.to || !positive {
            continue;
        }
        let mut score = 0.0;
        let mut any = required;
        let mut matched = true;
        for clause in &clauses {
            let frequency = words
                .windows(clause.words.len())
                .filter(|w| *w == clause.words)
                .count();
            match clause.sign {
                Sign::Required if frequency == 0 => matched = false,
                Sign::Excluded if frequency != 0 => matched = false,
                Sign::Optional if frequency != 0 => any = true,
                _ => (),
            }
            if frequency > 0 && clause.sign != Sign::Excluded {
                let weight: f64 = clause
                    .words
                    .iter()
                    .map(|w| {
                        let df = df[w.as_str()] as f64;
                        (1.0 + (n as f64 - df + 0.5) / (df + 0.5)).ln()
                    })
                    .sum();
                let len = words.len() as u32;
                let norm = if len <= 40 {
                    len
                } else {
                    let x = len - 24;
                    let shift = (32 - x.leading_zeros()).saturating_sub(4);
                    24 + (x >> shift << shift)
                };
                let f = frequency as f64;
                score +=
                    weight * f / (f + 0.9 * (0.6 + 0.4 * norm as f64 * n as f64 / total as f64));
            }
        }
        if matched && any {
            out.push(Found {
                id: d.id.clone(),
                date: d.date,
                score: score as f32,
            });
        }
    }
    out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    out
}

fn compare(view: View<'_>, docs: &[Doc], query: &str, dates: Dates) {
    let expected = model(docs, query, dates);
    assert_eq!(
        general_count(view, query, dates).unwrap(),
        expected.len() as u64,
        "{query}"
    );
    assert_eq!(
        Queries.count(view, query, dates).unwrap(),
        expected.len() as u64,
        "{query}"
    );
    for k in [0, 1, 3, 20, usize::MAX] {
        let got = general_top(view, query, k, dates).unwrap();
        let integrated = Queries.top(view, query, k, dates).unwrap();
        assert_eq!(integrated, got, "{query}");
        assert_eq!(got.len(), expected.len().min(k), "{query}");
        let mut ids = HashSet::new();
        for (i, hit) in got.iter().enumerate() {
            assert!(ids.insert(&hit.id));
            let want = expected.iter().find(|d| d.id == hit.id).unwrap();
            assert_eq!(hit.date, want.date);
            assert!(
                (hit.score - want.score).abs() < 1e-5,
                "{query}: {hit:?} != {want:?}"
            );
            assert!(
                (hit.score - expected[i].score).abs() < 1e-5,
                "{query}: rank {i}"
            );
        }
    }
}

#[test]
fn mixed_segments_mutable_deletions_dates_and_global_scores() {
    let dirs = [Dir::new(), Dir::new()];
    let docs = vec![
        doc("gone", "a a a b rare", -10, true),
        doc("", "a a a a b running", i64::MIN, false),
        doc("b", "a b b a c", 0, false),
        doc("empty", "!", 9, false),
        doc("d", &format!("a b {}", "c ".repeat(1000)), i64::MAX, false),
        doc("old-mem", "unique a b", 1, true),
        doc("mem", "a a b a b c runners running", 10, false),
        doc("unicode", "İ Straße Café 中 १२", 11, false),
    ];
    let segments = [
        segment(&dirs[0], &docs[..3]),
        segment(&dirs[1], &docs[3..5]),
    ];
    let mem = memory(&docs[5..]);
    let view = view(&segments, &mem);
    for query in [
        "a",
        "b a",
        "+a +b",
        "+b c",
        "\"a a\"",
        "\"a a a\"",
        "\"a b\" a-b",
        "-a",
        "a -rare",
        "+a -\"a b\"",
        "+absent a",
        "a a +a",
        "\"b a b\"",
        "running",
        "İ",
        "Straße Café",
        "a -unique",
        "\"a absent b\"",
        "",
        "+ ! -",
    ] {
        for dates in [
            Dates::ALL,
            Dates { from: 0, to: 10 },
            Dates {
                from: i64::MAX,
                to: i64::MAX,
            },
            Dates { from: 10, to: -10 },
        ] {
            compare(view, &docs, query, dates);
        }
    }
    // Date filtering never changes the statistics used to score a selected hit.
    let all = general_top(view, "a b", usize::MAX, Dates::ALL).unwrap();
    let filtered = general_top(view, "a b", usize::MAX, Dates { from: 10, to: 10 }).unwrap();
    assert_eq!(
        filtered[0].score,
        all.iter().find(|h| h.id == "mem").unwrap().score
    );
}

#[test]
fn empty_syntax_long_queries_and_k() {
    let mem = Mem::default();
    let empty = view(&[], &mem);
    for bad in ["\"", "a\"b", "\"a\"b", "+\"a", "-\"a\"+"] {
        assert!(matches!(
            general_count(empty, bad, Dates::ALL),
            Err(Error::Query(_))
        ));
        assert!(matches!(
            general_top(empty, bad, 0, Dates { from: 1, to: 0 }),
            Err(Error::Query(_))
        ));
        assert!(matches!(
            Queries.count(empty, bad, Dates::ALL),
            Err(Error::Query(_))
        ));
        assert!(matches!(
            Queries.top(empty, bad, 0, Dates { from: 1, to: 0 }),
            Err(Error::Query(_))
        ));
    }
    let docs = [
        doc("large", &"a ".repeat(2000), 0, false),
        doc("b", "b", 0, false),
    ];
    let mem = memory(&docs);
    let view = view(&[], &mem);
    compare(view, &docs, &"a ".repeat(200), Dates::ALL);
    compare(
        view,
        &docs,
        &format!("\"{}\"", "a ".repeat(1000)),
        Dates::ALL,
    );
    let long = "X".repeat(511);
    let docs = [doc("long-word", &long, 0, false)];
    let mem = memory(&docs);
    compare(self::view(&[], &mem), &docs, &long, Dates::ALL);
}

#[test]
fn streaming_queries_match_plain_model_on_random_mixed_views() {
    let mut seed = 391u64;
    fn next(seed: &mut u64, n: usize) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*seed >> 32) as usize % n
    }
    let vocabulary = ["a", "b", "c", "d", "running", "runs", "İ", "café"];
    let mut docs = Vec::new();
    for i in 0..150 {
        let len = next(&mut seed, 90);
        let text = (0..len)
            .map(|_| vocabulary[next(&mut seed, vocabulary.len())])
            .collect::<Vec<_>>()
            .join(" ");
        docs.push(doc(
            &format!("random-{i}"),
            &text,
            next(&mut seed, 10) as i64 - 5,
            next(&mut seed, 7) == 0,
        ));
    }
    let dirs = [Dir::new(), Dir::new()];
    let segments = [
        segment(&dirs[0], &docs[..60]),
        segment(&dirs[1], &docs[60..120]),
    ];
    let mem = memory(&docs[120..]);
    let view = view(&segments, &mem);
    for _ in 0..150 {
        let mut query = String::new();
        for _ in 0..1 + next(&mut seed, 5) {
            query.push_str(["", "+", "-"][next(&mut seed, 3)]);
            query.push('"');
            for _ in 0..1 + next(&mut seed, 4) {
                query.push_str(vocabulary[next(&mut seed, vocabulary.len())]);
                query.push(' ');
            }
            query.push_str("\" ");
        }
        let dates = if next(&mut seed, 2) == 0 {
            Dates::ALL
        } else {
            Dates { from: -2, to: 2 }
        };
        compare(view, &docs, &query, dates);
    }
}

#[test]
fn store_norms_and_id_errors_are_used() {
    let dir = Dir::new();
    let docs = [doc("x", &"a ".repeat(1000), 0, false)];
    let mut s = segment(&dir, &docs);
    assert_eq!(s.reader.len(0), 984);
    // Metadata has exact lengths for statistics, but scoring a disk posting must
    // read its rounded norm from Reader, not re-derive it from mutable metadata.
    let mem = Mem::default();
    let q = parse::Query::compile(parse("a").unwrap());
    let want = eval::top(view(std::slice::from_ref(&s), &mem), &q, 1, Dates::ALL).unwrap()[0].score;
    s.meta[0].len = 999;
    let mut v = view(std::slice::from_ref(&s), &mem);
    v.stats.words = 1000;
    assert_eq!(eval::top(v, &q, 1, Dates::ALL).unwrap()[0].score, want);
    drop(s);
    std::fs::write(dir.0.join("tables.ids"), [255]).unwrap();
    let s = Segment {
        reader: crate::index::store::Reader::open(&dir.0).unwrap(),
        meta: vec![Meta {
            date: 0,
            len: 1000,
            dead: false,
        }],
        deleted: 0,
        generation: 0,
    };
    assert!(matches!(
        eval::top(view(&[s], &mem), &q, 1, Dates::ALL),
        Err(Error::Index(_))
    ));
}

#[test]
fn clean_segment_and_unicode_fallback_agree_with_general_evaluator() {
    let dir = Dir::new();
    let docs = [
        doc("a", "running İ a a a", 5, false),
        doc("b", "runs café a b", 10, false),
    ];
    let segments = [segment(&dir, &docs)];
    let mem = Mem::default();
    let view = view(&segments, &mem);
    for input in [
        "running", "İ", "İ a", "\"İ a\"", "+a -b", "\"a a\"", "a-a", "a a a", "-running", "",
    ] {
        let count = general_count(view, input, Dates::ALL).unwrap();
        assert_eq!(
            Queries.count(view, input, Dates::ALL).unwrap(),
            count,
            "{input}"
        );
        for k in [0, 1, usize::MAX] {
            let want = general_top(view, input, k, Dates::ALL).unwrap();
            let got = Queries.top(view, input, k, Dates::ALL).unwrap();
            assert_eq!(got.len(), want.len(), "{input}");
            for (a, b) in got.iter().zip(&want) {
                assert!((a.score - b.score).abs() < 1e-6, "{input}");
            }
        }
    }
}

#[test]
fn long_disk_position_streams_and_rare_phrase_anchors() {
    let dir = Dir::new();
    let docs = [
        doc(
            "long",
            &format!("{}b {}a a b", "a ".repeat(9000), "z ".repeat(90000)),
            0,
            false,
        ),
        doc("short", "a b", 0, false),
        doc("deleted", "a a a b", 0, true),
    ];
    let segments = [segment(&dir, &docs)];
    let mem = Mem::default();
    let view = view(&segments, &mem);
    for query in [
        "\"a a\"",
        "\"a a b\"",
        "+\"a b\" -\"z a\"",
        "\"a b z\"",
        "+a +b",
        "a b",
        "\"z z z\"",
    ] {
        compare(view, &docs, query, Dates::ALL);
    }
}

#[test]
fn one_competitive_heap_is_exact_across_eligible_and_ineligible_sources() {
    let dirs = [Dir::new(), Dir::new(), Dir::new(), Dir::new()];
    let mut groups = vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for i in 0..257 {
        // Large, tempting scores in the first source must not establish a
        // threshold when deleted or excluded by the date range.
        groups[0].push(doc(
            &format!("early-{i}"),
            &format!("{}b c", "a ".repeat(20 + i % 30)),
            -1,
            i % 3 != 0,
        ));
        groups[1].push(doc(
            &format!("middle-{i}"),
            &format!("{}{} c", "a ".repeat(1 + i % 5), "b ".repeat(1 + i % 3)),
            0,
            i % 19 == 0,
        ));
        groups[2].push(doc(
            &format!("late-{i}"),
            &format!(
                "{}{}",
                "c ".repeat(1 + i % 7),
                "padding ".repeat(50 + i % 40)
            ),
            if i % 2 == 0 { i64::MAX } else { 0 },
            i % 29 == 0,
        ));
        // Resolve-and-stream sparse path with overlapping terms and empty docs.
        groups[3].push(doc(
            &format!("sparse-{i}"),
            if i % 101 == 0 { "a b c İ" } else { "" },
            0,
            false,
        ));
    }
    let mut segments: Vec<_> = dirs
        .iter()
        .zip(&groups)
        .map(|(d, g)| segment(d, g))
        .collect();
    let mut mutable_docs = vec![
        doc("mutable", "a b c c İ", 0, false),
        doc("dead-mutable", "a b c", 0, true),
    ];
    for i in 0..3 {
        mutable_docs.push(doc(
            &format!("padding-{i}"),
            &"padding ".repeat(20_000),
            0,
            false,
        ));
    }
    let mem = memory(&mutable_docs);
    let query_long = "a b c ".repeat(100);
    for _ in 0..2 {
        let view = view(&segments, &mem);
        for query in [
            "a b",
            "a a b",
            "a b c",
            "c İ",
            "a absent",
            "absent a absent",
            query_long.as_str(),
        ] {
            for dates in [
                Dates::ALL,
                Dates { from: 0, to: 0 },
                Dates {
                    from: i64::MAX,
                    to: i64::MAX,
                },
            ] {
                // A missing exclusion selects the exhaustive general evaluator,
                // keeping the same words, membership and global live statistics.
                let expected =
                    general_top(view, &format!("{query} -neverpresent"), usize::MAX, dates)
                        .unwrap();
                for k in [0, 1, 10, 64, 65, 128, usize::MAX] {
                    let got = general_top(view, query, k, dates).unwrap();
                    assert_eq!(
                        got.len(),
                        expected.len().min(k),
                        "{query}, {dates:?}, k={k}"
                    );
                    let mut ids = HashSet::new();
                    for (hit, rank) in got.iter().zip(&expected) {
                        assert!(ids.insert(&hit.id));
                        let exact = expected.iter().find(|h| h.id == hit.id).unwrap();
                        assert_eq!(hit.date, exact.date);
                        let tolerance = 1e-6 * query.split_whitespace().count() as f32;
                        assert!(
                            (hit.score - exact.score).abs() <= tolerance,
                            "{query}: {hit:?} vs{exact:?}"
                        );
                        assert!(
                            (hit.score - rank.score).abs() <= tolerance,
                            "{query}: wrong rank"
                        );
                    }
                }
            }
        }
        segments.reverse();
    }
}

#[test]
fn selective_date_driver_matches_exhaustive_for_unsorted_dates_and_all_k() {
    let dirs = [Dir::new(), Dir::new()];
    let mut docs = Vec::new();
    for i in 0..1536 {
        let date = match i % 521 {
            0 => i64::MIN,
            1 => i64::MAX,
            _ => ((i * 37 + i / 512 * 17) % 577) as i64 - 250,
        };
        let text = if i % 67 == 0 {
            String::new()
        } else {
            format!(
                "{}{}{}{}{}",
                "a ".repeat(1 + i % 5),
                if i % 2 == 0 { "b b " } else { "" },
                if i % 3 == 0 { "c " } else { "" },
                if i % 509 == 0 { "rarea rareb " } else { "" },
                "padding ".repeat(i % 43)
            )
        };
        docs.push(doc(&format!("date-{i}"), &text, date, i % 19 == 0));
    }
    let segments = [
        segment(&dirs[0], &docs[..512]),
        segment(&dirs[1], &docs[512..1024]),
    ];
    let mem = memory(&docs[1024..]);
    let view = view(&segments, &mem);
    for query in [
        "a b",
        "a b c",
        "a a b",
        "a absent",
        "rarea rareb",
        "a a a b c",
    ] {
        let all = general_top(view, query, usize::MAX, Dates::ALL).unwrap();
        for dates in [
            Dates::ALL,
            Dates { from: 0, to: 19 },
            Dates { from: -80, to: 80 },
            Dates {
                from: i64::MIN,
                to: i64::MIN,
            },
            Dates {
                from: i64::MAX,
                to: i64::MAX,
            },
            Dates { from: 20, to: 0 },
        ] {
            // The missing exclusion forces the unpruned general path. Broad
            // ranges also verify that an abandoned date plan leaves cursors intact.
            let expected =
                general_top(view, &format!("{query} -neverpresent"), usize::MAX, dates).unwrap();
            for k in [0, 1, 10, 50, 64, 65, 128, usize::MAX] {
                let got = general_top(view, query, k, dates).unwrap();
                assert_eq!(
                    got.len(),
                    expected.len().min(k),
                    "{query}, {dates:?}, k={k}"
                );
                let mut ids = HashSet::new();
                for (hit, rank) in got.iter().zip(&expected) {
                    assert!(ids.insert(&hit.id));
                    let exact = expected.iter().find(|h| h.id == hit.id).unwrap();
                    assert_eq!(hit.date, exact.date);
                    assert!(
                        (hit.score - exact.score).abs() < 1e-6,
                        "{query}: {hit:?} vs{exact:?}"
                    );
                    assert!((hit.score - rank.score).abs() < 1e-6, "{query}: wrong rank");
                    assert!(
                        (hit.score - all.iter().find(|h| h.id == hit.id).unwrap().score).abs()
                            < 1e-6,
                        "date filtering must not change global statistics"
                    );
                }
            }
        }
    }
}
