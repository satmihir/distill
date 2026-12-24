// Streaming compaction of immutable segments and the mutable tail.
//
// Document maps are dense arrays (not hashes); postings are decoded one at a
// time. Only one posting's positions and one dictionary entry per segment are
// retained, apart from the sorted references to the in-memory dictionary.
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::Path;

use crate::index::store::{Reader, Writer};
use crate::index::{Mem, Meta, Segment};

pub(super) fn build(
    path: &Path,
    generation: u64,
    segments: &[Segment],
    mem: &Mem,
) -> crate::index::Result<Segment> {
    let mut writer = Writer::create(path)?;
    let mut meta: Vec<Meta> = Vec::new();
    let mut maps = Vec::with_capacity(segments.len() + 1);
    for segment in segments {
        let mut map = Vec::with_capacity(segment.meta.len());
        for (doc, &entry) in segment.meta.iter().enumerate() {
            if entry.dead {
                map.push(u32::MAX);
            } else {
                let new_doc = u32::try_from(meta.len())
                    .map_err(|_| crate::index::Error::Index("too many documents".into()))?;
                if new_doc == u32::MAX {
                    return Err(crate::index::Error::Index("too many documents".into()));
                }
                writer.doc(&segment.reader.id(doc as u32)?, entry.len)?;
                map.push(new_doc);
                meta.push(entry);
            }
        }
        maps.push(map);
    }
    let mut map = Vec::with_capacity(mem.meta.len());
    for (doc, &entry) in mem.meta.iter().enumerate() {
        if entry.dead {
            map.push(u32::MAX);
        } else {
            let new_doc = u32::try_from(meta.len())
                .map_err(|_| crate::index::Error::Index("too many documents".into()))?;
            if new_doc == u32::MAX {
                return Err(crate::index::Error::Index("too many documents".into()));
            }
            writer.doc(&mem.ids[doc], entry.len)?;
            map.push(new_doc);
            meta.push(entry);
        }
    }
    maps.push(map);

    let mut mem_terms: Vec<_> = mem.terms.iter().collect();
    mem_terms.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut dictionaries: Vec<_> = segments.iter().map(|s| s.reader.terms()).collect();
    // The source index breaks ties, ensuring segment order then memory order.
    let mut heap = BinaryHeap::new();
    for (source, dictionary) in dictionaries.iter_mut().enumerate() {
        if let Some((term, word)) = dictionary.next() {
            heap.push(Reverse((word, source, term as usize)));
        }
    }
    let mem_source = segments.len();
    if let Some((word, _)) = mem_terms.first() {
        heap.push(Reverse(((*word).clone(), mem_source, 0usize)));
    }

    let mut positions = Vec::new();
    while let Some(Reverse((word, source, term))) = heap.pop() {
        let mut current = Some((source, term));
        let mut begun = false;
        while let Some((source, term)) = current {
            if source < segments.len() {
                let segment = &segments[source];
                let mut cursor = segment.reader.cursor(term as u32);
                while cursor.doc() != u32::MAX {
                    let old = cursor.doc() as usize;
                    let doc = maps[source][old];
                    if doc != u32::MAX {
                        if !begun {
                            writer.begin_term(&word)?;
                            begun = true;
                        }
                        cursor.positions(&mut positions);
                        writer.posting(doc, &positions)?;
                    }
                    cursor.next();
                }
                if let Some((next_term, next_word)) = dictionaries[source].next() {
                    heap.push(Reverse((next_word, source, next_term as usize)));
                }
            } else {
                let postings = &mem_terms[term].1;
                let mut at = 0;
                while at < postings.len() {
                    let old = postings[at].0 as usize;
                    let start = at;
                    while at < postings.len() && postings[at].0 as usize == old {
                        at += 1;
                    }
                    let doc = maps[source][old];
                    if doc != u32::MAX {
                        if !begun {
                            writer.begin_term(&word)?;
                            begun = true;
                        }
                        positions.clear();
                        positions.extend(postings[start..at].iter().map(|p| p.1));
                        writer.posting(doc, &positions)?;
                    }
                }
                if let Some((next_word, _)) = mem_terms.get(term + 1) {
                    heap.push(Reverse(((*next_word).clone(), source, term + 1)));
                }
            }
            current = if heap
                .peek()
                .is_some_and(|Reverse((next, _, _))| next == &word)
            {
                let Reverse((_, source, term)) = heap.pop().unwrap();
                Some((source, term))
            } else {
                None
            };
        }
    }
    writer.finish()?;
    let mut reader = Reader::open(path)?;
    reader.accelerate_terms();
    Ok(Segment {
        reader,
        meta,
        deleted: 0,
        generation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    struct Dir(std::path::PathBuf);
    impl Dir {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "compact-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&p).unwrap();
            Self(p)
        }
        fn child(&self, name: &str) -> std::path::PathBuf {
            let p = self.0.join(name);
            std::fs::create_dir(&p).unwrap();
            p
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }
    fn m(date: i64, len: u32, dead: bool) -> Meta {
        Meta { date, len, dead }
    }
    #[test]
    fn merges_order_positions_and_dead_only_terms() {
        let dir = Dir::new();
        let a = dir.child("a");
        let b = dir.child("b");
        let mut w = Writer::create(&a).unwrap();
        w.doc("old", 2).unwrap();
        w.doc("live", 100).unwrap();
        w.doc("empty", 0).unwrap();
        w.begin_term("gone").unwrap();
        w.posting(0, &[1]).unwrap();
        w.begin_term("shared").unwrap();
        w.posting(0, &[0]).unwrap();
        w.posting(1, &[3, 80]).unwrap();
        w.finish().unwrap();
        let mut w = Writer::create(&b).unwrap();
        w.doc("second", 3).unwrap();
        w.begin_term("shared").unwrap();
        w.posting(0, &[2]).unwrap();
        w.finish().unwrap();
        let segments = vec![
            Segment {
                reader: Reader::open(&a).unwrap(),
                meta: vec![m(1, 2, true), m(2, 100, false), m(3, 0, false)],
                deleted: 1,
                generation: 1,
            },
            Segment {
                reader: Reader::open(&b).unwrap(),
                meta: vec![m(4, 3, false)],
                deleted: 0,
                generation: 2,
            },
        ];
        let mut mem = Mem::default();
        mem.ids = vec!["deleted".into(), "tail".into()];
        mem.meta = vec![m(5, 1, true), m(6, 4, false)];
        mem.deleted = 1;
        mem.terms.insert("gone".into(), vec![(0, 0)]);
        mem.terms
            .insert("shared".into(), vec![(0, 0), (1, 1), (1, 3)]);
        mem.terms.insert("z".into(), vec![(1, 2)]);
        let result = build(&dir.child("out"), 7, &segments, &mem).unwrap();
        assert_eq!(result.generation, 7);
        assert_eq!(result.deleted, 0);
        assert_eq!(
            result
                .meta
                .iter()
                .map(|m| (m.date, m.len, m.dead))
                .collect::<Vec<_>>(),
            vec![(2, 100, false), (3, 0, false), (4, 3, false), (6, 4, false)]
        );
        assert_eq!(
            (0..4)
                .map(|i| result.reader.id(i).unwrap())
                .collect::<Vec<_>>(),
            ["live", "empty", "second", "tail"]
        );
        assert_eq!(result.reader.term("gone"), None);
        let mut c = result.reader.cursor(result.reader.term("shared").unwrap());
        let mut p = Vec::new();
        for (doc, expected) in [(0, vec![3, 80]), (2, vec![2]), (3, vec![1, 3])] {
            assert_eq!(c.doc(), doc);
            c.positions(&mut p);
            assert_eq!(p, expected);
            c.next();
        }
        assert_eq!(c.doc(), u32::MAX);
        assert_eq!(result.reader.len(0), 96);
        let c = result.reader.cursor(result.reader.term("z").unwrap());
        assert_eq!(c.doc(), 3);
        c.positions(&mut p);
        assert_eq!(p, [2]);
        let empty = build(&dir.child("empty"), 9, &[], &Mem::default()).unwrap();
        assert_eq!(empty.reader.documents(), 0);
    }
}
