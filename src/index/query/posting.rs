//! A forward-only posting, borrowing either immutable compressed data or mutable pairs.
use crate::index::store::Cursor;
use crate::index::{Mem, Meta, Segment};

pub(super) enum Posting<'a> {
    Disk(Cursor<'a>),
    Mem {
        pairs: &'a [(u32, u32)],
        at: usize,
        end: usize,
    },
    Empty,
}
impl<'a> Posting<'a> {
    pub fn mem(pairs: &'a [(u32, u32)]) -> Self {
        let end = pairs
            .first()
            .map_or(0, |p| pairs.partition_point(|q| q.0 == p.0));
        Self::Mem { pairs, at: 0, end }
    }
    pub fn doc(&self) -> u32 {
        match self {
            Self::Disk(c) => c.doc(),
            Self::Mem { pairs, at, .. } => pairs.get(*at).map_or(u32::MAX, |p| p.0),
            Self::Empty => u32::MAX,
        }
    }
    pub fn freq(&self) -> u32 {
        match self {
            Self::Disk(c) => c.freq(),
            Self::Mem { at, end, .. } => (end - at) as u32,
            Self::Empty => 0,
        }
    }
    pub fn next(&mut self) {
        match self {
            Self::Disk(c) => c.next(),
            Self::Mem { pairs, at, end } => {
                *at = *end;
                *end = pairs
                    .get(*at)
                    .map_or(*at, |p| *at + pairs[*at..].partition_point(|q| q.0 == p.0));
            }
            Self::Empty => (),
        }
    }
    pub fn advance(&mut self, target: u32) {
        if self.doc() >= target {
            return;
        }
        match self {
            Self::Disk(c) => c.advance(target),
            Self::Mem { pairs, at, end } => {
                *at += pairs[*at..].partition_point(|p| p.0 < target);
                *end = pairs
                    .get(*at)
                    .map_or(*at, |p| *at + pairs[*at..].partition_point(|q| q.0 == p.0));
            }
            Self::Empty => (),
        }
    }
    pub fn positions(&self) -> impl Iterator<Item = u32> + '_ {
        let disk = if let Self::Disk(c) = self {
            Some(c.position_iter())
        } else {
            None
        };
        let mem = if let Self::Mem { pairs, at, end } = self {
            &pairs[*at..*end]
        } else {
            &[]
        };
        disk.into_iter().flatten().chain(mem.iter().map(|p| p.1))
    }
}

#[derive(Clone, Copy)]
pub(super) enum Source<'a> {
    Disk(&'a Segment),
    Mem(&'a Mem),
}
impl<'a> Source<'a> {
    pub fn meta(self) -> &'a [Meta] {
        match self {
            Self::Disk(s) => &s.meta,
            Self::Mem(m) => &m.meta,
        }
    }
    pub fn len(self, doc: u32) -> u32 {
        match self {
            Self::Disk(s) => s.reader.len(doc),
            Self::Mem(m) => rounded(m.meta[doc as usize].len),
        }
    }
    pub fn posting(self, word: &str) -> (Posting<'a>, u64) {
        match self {
            Self::Disk(s) => s.reader.term(word).map_or((Posting::Empty, 0), |t| {
                (Posting::Disk(s.reader.cursor(t)), s.reader.df(t) as u64)
            }),
            Self::Mem(m) => m.terms.get(word).map_or((Posting::Empty, 0), |pairs| {
                let mut previous = u32::MAX;
                let mut df = 0;
                for &(doc, _) in pairs {
                    if previous != doc {
                        df += 1;
                        previous = doc;
                    }
                }
                (Posting::mem(pairs), df)
            }),
        }
    }
    pub fn live_df(self, word: &str) -> u64 {
        match self {
            Self::Disk(s) => {
                let Some(term) = s.reader.term(word) else {
                    return 0;
                };
                if s.deleted == 0 {
                    return s.reader.df(term) as u64;
                }
                let mut c = s.reader.cursor(term);
                let mut count = 0;
                while c.doc() != u32::MAX {
                    count += u64::from(!s.meta[c.doc() as usize].dead);
                    c.next();
                }
                count
            }
            Self::Mem(m) => {
                let Some(pairs) = m.terms.get(word) else {
                    return 0;
                };
                let mut previous = u32::MAX;
                let mut count = 0;
                for &(doc, _) in pairs {
                    if previous != doc {
                        count += u64::from(!m.meta[doc as usize].dead);
                        previous = doc;
                    }
                }
                count
            }
        }
    }
}

fn rounded(len: u32) -> u32 {
    if len <= 40 {
        return len;
    }
    let rest = len - 24;
    let shift = 28 - rest.leading_zeros();
    24 + ((rest >> shift) << shift)
}
