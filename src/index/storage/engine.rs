//! Live generations use an atomically published manifest checkpoint and complete
//! append-log frames for later commits. Generation directories are immutable, and
//! the previous checkpoint's directories remain until the next publication.
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::index::{Error, Result, Stats};
use crate::index::{Mem, Meta, Segment, View};

const MANIFEST: &str = "live-manifest";
const TEMP: &str = "live-manifest.tmp";
const PREFIX: &str = "live-segment-";
const MAGIC: &[u8; 8] = b"LIVE0002";
const LOG_PREFIX: &str = "live-log-";
const FLUSH_WORDS: u64 = 6000;
// Small, simultaneously active indexes must not each retain a large postings map.
const SMALL_INDEX_WORDS: u64 = 10_000;
const SMALL_TAIL_WORDS: u64 = 2_000;
// A small rolling history can defer rewriting a dirty segment until commit;
// still cap its mutable tail even if it is not committed for a long time.
const SMALL_DIRTY_TAIL_WORDS: u64 = SMALL_TAIL_WORDS * 4 / 3;
const FLUSH_DOCS: usize = 512;

#[derive(Clone, Copy)]
enum Location {
    Segment(usize, usize),
    Mem(usize),
}

pub(in crate::index) struct State {
    dir: PathBuf,
    segments: Vec<Segment>,
    mem: Mem,
    stats: Stats,
    nonempty: u64,
    // Built only on first mutation; opening and querying never decode all ids.
    ids: Option<HashMap<String, Location>>,
    committed: HashSet<u64>,
    next: u64,
    log: Option<u64>,
    log_end: u64,
    checkpoint: bool,
    committed_mem: usize,
    deaths: Vec<(usize, usize)>,
}

impl State {
    pub(in crate::index) fn open(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let dir = fs::canonicalize(dir)?;
        let mut state = Self {
            dir,
            segments: Vec::new(),
            mem: Mem::default(),
            stats: Stats {
                documents: 0,
                words: 0,
            },
            nonempty: 0,
            ids: None,
            committed: HashSet::new(),
            next: 0,
            log: None,
            log_end: 0,
            checkpoint: true,
            committed_mem: 0,
            deaths: Vec::new(),
        };
        match fs::read(state.dir.join(MANIFEST)) {
            Ok(bytes) => state.load(&bytes)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        if let Some(log) = state.log {
            state.replay(log)?;
        }
        state.committed_mem = state.mem.ids.len();
        state.clean()?;
        Ok(state)
    }

    pub(in crate::index) fn view(&self) -> View<'_> {
        View {
            segments: &self.segments,
            mem: &self.mem,
            stats: self.stats,
            nonempty: self.nonempty,
        }
    }

    fn ensure_ids(&mut self) -> Result<()> {
        if self.ids.is_some() {
            return Ok(());
        }
        let mut ids = HashMap::new();
        for (s, segment) in self.segments.iter().enumerate() {
            for (d, meta) in segment.meta.iter().enumerate() {
                if !meta.dead {
                    ids.insert(segment.reader.id(d as u32)?, Location::Segment(s, d));
                }
            }
        }
        for (d, meta) in self.mem.meta.iter().enumerate() {
            if !meta.dead {
                ids.insert(self.mem.ids[d].clone(), Location::Mem(d));
            }
        }
        self.ids = Some(ids);
        Ok(())
    }

    pub(in crate::index) fn add(&mut self, id: &str, text: &str, date: i64) -> Result<()> {
        self.delete(id)?;
        let doc = self.mem.push(id, text, date) as usize;
        let meta = self.mem.meta[doc];
        self.include(meta);
        self.ids
            .as_mut()
            .unwrap()
            .insert(id.to_owned(), Location::Mem(doc));
        if self.stats.words < SMALL_INDEX_WORDS {
            let words = self.mem.meta.iter().map(|m| u64::from(m.len)).sum();
            let limit = if self.segments.iter().any(|s| s.deleted != 0) {
                SMALL_DIRTY_TAIL_WORDS
            } else {
                SMALL_TAIL_WORDS
            };
            if words >= limit {
                self.compact_tiered(words)?;
                // Keep the published generation for rollback, not superseded spills.
                self.clean()?;
            }
        }
        Ok(())
    }

    pub(in crate::index) fn delete(&mut self, id: &str) -> Result<bool> {
        self.ensure_ids()?;
        let Some(location) = self.ids.as_mut().unwrap().remove(id) else {
            return Ok(false);
        };
        match location {
            Location::Segment(s, d) => self.deaths.push((s, d)),
            Location::Mem(d) if d < self.committed_mem => self.deaths.push((usize::MAX, d)),
            _ => (),
        }
        let meta = match location {
            Location::Segment(s, d) => {
                let segment = &mut self.segments[s];
                segment.deleted += 1;
                segment.meta[d].dead = true;
                segment.meta[d]
            }
            Location::Mem(d) => {
                self.mem.deleted += 1;
                self.mem.meta[d].dead = true;
                self.mem.meta[d]
            }
        };
        self.stats.documents -= 1;
        self.stats.words -= u64::from(meta.len);
        self.nonempty -= u64::from(meta.len != 0);
        Ok(true)
    }

    fn include(&mut self, meta: Meta) {
        if !meta.dead {
            self.stats.documents += 1;
            self.stats.words += u64::from(meta.len);
            self.nonempty += u64::from(meta.len != 0);
        }
    }

    /// Build a replacement for a suffix without changing the old view on failure.
    fn compact(&mut self, start: usize) -> Result<()> {
        let generation = self.next;
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| Error::Index("generation overflow".into()))?;
        let path = self.dir.join(format!("{PREFIX}{generation:016x}"));
        fs::create_dir(&path)?;
        let result = (|| {
            let segment =
                super::compact::build(&path, generation, &self.segments[start..], &self.mem)?;
            let mut data = Vec::with_capacity(segment.meta.len() * 12 + 8);
            put_u64(&mut data, segment.meta.len() as u64);
            for m in &segment.meta {
                put_i64(&mut data, m.date);
                put_u32(&mut data, m.len);
            }
            fs::write(path.join("live-meta"), data)?;
            Ok(segment)
        })();
        let segment = match result {
            Ok(s) => s,
            Err(e) => {
                let _ = fs::remove_dir_all(path);
                return Err(e);
            }
        };
        // compact preserves input document order, so existing id locations can be
        // remapped without decoding the newly built store on the next add.
        if let Some(ids) = &mut self.ids {
            let mut maps = Vec::new();
            let mut next = 0usize;
            for metas in self.segments[start..]
                .iter()
                .map(|s| &s.meta)
                .chain(std::iter::once(&self.mem.meta))
            {
                let mut map = Vec::with_capacity(metas.len());
                for m in metas {
                    map.push(next);
                    if !m.dead {
                        next += 1;
                    }
                }
                maps.push(map);
            }
            for location in ids.values_mut() {
                let doc = match *location {
                    Location::Segment(s, d) if s >= start => Some(maps[s - start][d]),
                    Location::Mem(d) => Some(maps.last().unwrap()[d]),
                    _ => None,
                };
                if let Some(d) = doc {
                    *location = Location::Segment(start, d);
                }
            }
        }
        self.checkpoint = true;
        self.segments.truncate(start);
        self.segments.push(segment);
        self.mem = Mem::default();
        Ok(())
    }

    pub(in crate::index) fn merge(&mut self) -> Result<()> {
        if self.segments.len() == 1 && self.segments[0].deleted == 0 && self.mem.ids.is_empty() {
            // A commit after even a no-op merge must retire an interrupted
            // log tail, without losing the last committed checkpoint meanwhile.
            self.checkpoint = true;
            return self.clean();
        }
        if self.stats.documents == 0 {
            self.checkpoint = true;
            self.segments.clear();
            self.mem = Mem::default();
            self.ids = None;
        } else {
            self.compact(0)?;
        }
        // Retain the committed generations for rollback and the new current
        // view, but discard any superseded uncommitted merges immediately.
        self.clean()
    }

    // Size-tiered carry: don't repeatedly rewrite a large prefix for tiny tails.
    fn compact_tiered(&mut self, words: u64) -> Result<()> {
        let mut size = words.max(self.mem.ids.len() as u64);
        let mut start = self.segments.len();
        while start > 0 {
            let seg = &self.segments[start - 1];
            let n = seg
                .meta
                .iter()
                .map(|m| u64::from(m.len))
                .sum::<u64>()
                .max(seg.meta.len() as u64);
            if n > size.saturating_mul(4) {
                break;
            }
            size = size.saturating_add(n);
            start -= 1;
        }
        self.compact(start)
    }

    pub(in crate::index) fn commit(&mut self) -> Result<()> {
        let words: u64 = self.mem.meta.iter().map(|m| u64::from(m.len)).sum();
        if words >= FLUSH_WORDS
            || self.mem.ids.len() >= FLUSH_DOCS
            || (self.stats.words < SMALL_INDEX_WORDS
                && !self.segments.is_empty()
                && !self.mem.ids.is_empty())
        {
            self.compact_tiered(words)?;
        }
        if self.checkpoint || self.log.is_none() {
            let log = self.next;
            self.next = self
                .next
                .checked_add(1)
                .ok_or_else(|| Error::Index("generation overflow".into()))?;
            let bytes = self.encode(log);
            fs::write(self.dir.join(TEMP), bytes)?;
            fs::rename(self.dir.join(TEMP), self.dir.join(MANIFEST))?;
            self.log = Some(log);
            self.log_end = 0;
            self.checkpoint = false;
            self.committed = self.segments.iter().map(|s| s.generation).collect();
            // Publication succeeded even if cleanup subsequently fails. Keep the
            // in-process log baseline consistent with the published checkpoint.
            self.committed_mem = self.mem.ids.len();
            self.deaths = Vec::new();
            self.clean()?;
        } else if !self.deaths.is_empty() || self.committed_mem != self.mem.ids.len() {
            self.append_delta()?;
        }
        self.committed_mem = self.mem.ids.len();
        self.deaths = Vec::new();
        Ok(())
    }

    pub(in crate::index) fn purge(&mut self) -> Result<()> {
        self.merge()?;
        // Even a no-op merge must replace a log containing an interrupted
        // transaction, so no uncommitted deleted text survives the purge.
        self.checkpoint = true;
        self.commit()?;
        // commit's cleanup removes the previous generation and its manifest temp.
        Ok(())
    }

    fn clean(&mut self) -> Result<()> {
        let current: HashSet<_> = self.segments.iter().map(|s| s.generation).collect();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name == TEMP {
                remove(&entry.path())?;
                continue;
            }
            if let Some(suffix) = name.strip_prefix(LOG_PREFIX) {
                if suffix.len() == 16
                    && suffix
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    if let Ok(g) = u64::from_str_radix(suffix, 16) {
                        self.next = self.next.max(g.saturating_add(1));
                        if self.log != Some(g) {
                            remove(&entry.path())?;
                        }
                    }
                }
                continue;
            }
            if let Some(suffix) = name.strip_prefix(PREFIX) {
                if suffix.len() != 16
                    || !suffix
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    continue;
                }
                if let Ok(g) = u64::from_str_radix(suffix, 16) {
                    self.next = self.next.max(g.saturating_add(1));
                    if !current.contains(&g) && !self.committed.contains(&g) {
                        remove(&entry.path())?;
                    }
                }
            }
        }
        Ok(())
    }

    fn log_path(&self, log: u64) -> PathBuf {
        self.dir.join(format!("{LOG_PREFIX}{log:016x}"))
    }

    // A complete frame is published by its trailing length. A failed append is
    // truncated to the last successfully written frame before a later attempt.
    fn append_delta(&mut self) -> Result<()> {
        let mut b = Vec::new();
        // An impossible legacy death count marks compact frames with zigzag dates.
        put_u64(&mut b, u64::MAX - 1);
        put_var(&mut b, self.deaths.len() as u64);
        for &(s, d) in &self.deaths {
            put_var(&mut b, if s == usize::MAX { 0 } else { s as u64 + 1 });
            put_var(&mut b, d as u64);
        }
        self.encode_mem(&mut b, self.committed_mem);
        let len = b.len() as u64;
        let mut file = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .open(self.log_path(self.log.unwrap()))?;
        file.set_len(self.log_end)?;
        file.seek(SeekFrom::Start(self.log_end))?;
        file.write_all(&len.to_le_bytes())?;
        file.write_all(&b)?;
        file.write_all(&len.to_le_bytes())?;
        self.log_end += 16 + len;
        Ok(())
    }

    fn replay(&mut self, log: u64) -> Result<()> {
        let mut file = match fs::File::open(self.log_path(log)) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        let size = file.metadata()?.len();
        loop {
            if size.saturating_sub(self.log_end) < 16 {
                break;
            }
            let mut n = [0; 8];
            file.read_exact(&mut n)?;
            let len = u64::from_le_bytes(n);
            if len > size - self.log_end - 16 {
                break;
            }
            let mut data = vec![0; usize::try_from(len).map_err(|_| bad())?];
            file.read_exact(&mut data)?;
            file.read_exact(&mut n)?;
            if u64::from_le_bytes(n) != len {
                break;
            }
            self.apply_delta(&data)?;
            self.log_end += 16 + len;
        }
        Ok(())
    }

    fn apply_delta(&mut self, bytes: &[u8]) -> Result<()> {
        let mut r = Input(bytes);
        let first = r.u64()?;
        let zigzag_dates = first == u64::MAX - 1;
        let compact = first == u64::MAX || zigzag_dates;
        let deaths = if compact {
            r.var_count()?
        } else {
            usize::try_from(first).map_err(|_| bad())?
        };
        if deaths > r.0.len() {
            return Err(bad());
        }
        for _ in 0..deaths {
            let s = if compact {
                let n = r.var()?;
                if n == 0 {
                    u64::MAX
                } else {
                    n - 1
                }
            } else {
                r.u64()?
            };
            let d =
                usize::try_from(if compact { r.var()? } else { r.u64()? }).map_err(|_| bad())?;
            let m = if s == u64::MAX {
                let m = self.mem.meta.get_mut(d).ok_or_else(bad)?;
                if m.dead {
                    return Err(bad());
                }
                m.dead = true;
                self.mem.deleted += 1;
                *m
            } else {
                let segment = self
                    .segments
                    .get_mut(usize::try_from(s).map_err(|_| bad())?)
                    .ok_or_else(bad)?;
                let m = segment.meta.get_mut(d).ok_or_else(bad)?;
                if m.dead {
                    return Err(bad());
                }
                m.dead = true;
                segment.deleted += 1;
                *m
            };
            self.stats.documents -= 1;
            self.stats.words -= u64::from(m.len);
            self.nonempty -= u64::from(m.len != 0);
        }
        let base = u32::try_from(self.mem.ids.len()).map_err(|_| bad())?;
        let docs = if compact { r.var_count()? } else { r.count()? };
        for _ in 0..docs {
            let id = if compact {
                r.var_string()?
            } else {
                r.string()?
            };
            let date = if zigzag_dates {
                let n = r.var()?;
                ((n >> 1) as i64) ^ -((n & 1) as i64)
            } else {
                r.i64()?
            };
            let len = if compact {
                u32::try_from(r.var()?).map_err(|_| bad())?
            } else {
                r.u32()?
            };
            let dead = r.byte()?;
            if dead > 1 {
                return Err(bad());
            }
            let m = Meta {
                date,
                len,
                dead: dead != 0,
            };
            if m.dead {
                self.mem.deleted += 1;
            }
            self.include(m);
            self.mem.ids.push(id);
            self.mem.meta.push(m);
        }
        let terms = r.count()?;
        for _ in 0..terms {
            let term = if compact {
                r.var_string()?
            } else {
                r.string()?
            };
            let count = if compact { r.var_count()? } else { r.count()? };
            let postings = self.mem.terms.entry(term).or_default();
            let mut doc = base;
            let mut pos = 0u32;
            for _ in 0..count {
                if compact {
                    let gap = u32::try_from(r.var()?).map_err(|_| bad())?;
                    doc = doc.checked_add(gap).ok_or_else(bad)?;
                    if gap != 0 {
                        pos = 0;
                    }
                    pos = pos
                        .checked_add(u32::try_from(r.var()?).map_err(|_| bad())?)
                        .ok_or_else(bad)?;
                    if doc as usize >= self.mem.meta.len() {
                        return Err(bad());
                    }
                    postings.push((doc, pos));
                } else {
                    postings.push((r.u32()?, r.u32()?));
                }
            }
        }
        if !r.0.is_empty() {
            return Err(bad());
        }
        Ok(())
    }

    // Mutable postings are already ordered by document and position. This is
    // the common payload of a delta (start at the committed tail) and a full
    // checkpoint (start at zero), so neither path re-tokenizes or re-stems.
    fn encode_mem(&self, b: &mut Vec<u8>, start: usize) {
        put_var(b, (self.mem.ids.len() - start) as u64);
        for d in start..self.mem.ids.len() {
            let m = self.mem.meta[d];
            put_var_str(b, &self.mem.ids[d]);
            put_var(b, ((m.date as u64) << 1) ^ ((m.date >> 63) as u64));
            put_var(b, u64::from(m.len));
            b.push(m.dead as u8);
        }
        let count_at = b.len();
        put_u64(b, 0);
        let mut count = 0u64;
        for (term, postings) in &self.mem.terms {
            let first = postings.partition_point(|&(doc, _)| (doc as usize) < start);
            if first == postings.len() {
                continue;
            }
            count += 1;
            put_var_str(b, term);
            put_var(b, (postings.len() - first) as u64);
            let mut previous_doc = start as u32;
            let mut previous_pos = 0;
            for &(doc, pos) in &postings[first..] {
                let gap = doc - previous_doc;
                if gap != 0 {
                    previous_pos = 0;
                }
                put_var(b, u64::from(gap));
                put_var(b, u64::from(pos - previous_pos));
                previous_doc = doc;
                previous_pos = pos;
            }
        }
        b[count_at..count_at + 8].copy_from_slice(&count.to_le_bytes());
    }

    fn encode(&self, log: u64) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        put_u64(&mut b, self.segments.len() as u64);
        for s in &self.segments {
            put_u64(&mut b, s.generation);
            put_u64(&mut b, s.meta.len() as u64);
            for m in &s.meta {
                b.push(m.dead as u8);
            }
        }
        // An impossible legacy document count marks a compact, length-delimited
        // payload using the same codec as an append frame, with no deaths: the
        // segment masks and each mutable record already contain their dead bits.
        put_u64(&mut b, u64::MAX);
        let length_at = b.len();
        put_u64(&mut b, 0);
        let start = b.len();
        put_u64(&mut b, u64::MAX - 1);
        put_var(&mut b, 0);
        self.encode_mem(&mut b, 0);
        let length = (b.len() - start) as u64;
        b[length_at..length_at + 8].copy_from_slice(&length.to_le_bytes());
        put_u64(&mut b, log);
        b
    }

    fn load(&mut self, bytes: &[u8]) -> Result<()> {
        let mut r = Input(bytes);
        if r.take(8)? != MAGIC {
            return Err(bad());
        }
        let count = r.count()?;
        for _ in 0..count {
            let generation = r.u64()?;
            let n = r.count()?;
            let mask = r.take(n)?;
            let path = self.dir.join(format!("{PREFIX}{generation:016x}"));
            let data = fs::read(path.join("live-meta"))?;
            let mut m = Input(&data);
            if m.count()? != n {
                return Err(bad());
            }
            let mut meta = Vec::with_capacity(n);
            for &dead in mask {
                if dead > 1 {
                    return Err(bad());
                }
                meta.push(Meta {
                    date: m.i64()?,
                    len: m.u32()?,
                    dead: dead != 0,
                });
            }
            if !m.0.is_empty() {
                return Err(bad());
            }
            let mut reader = crate::index::store::Reader::open(&path)?;
            if reader.documents() as usize != n {
                return Err(bad());
            }
            // Keep the many-small-index case lean. Larger reopened segments
            // benefit from the same bounded dictionary built on compaction.
            if n >= 256 {
                reader.accelerate_terms();
            }
            let deleted = meta.iter().filter(|m| m.dead).count();
            for &m in &meta {
                self.include(m);
            }
            self.committed.insert(generation);
            self.next = self.next.max(generation.saturating_add(1));
            self.segments.push(Segment {
                reader,
                meta,
                deleted,
                generation,
            });
        }
        let marker = r.u64()?;
        if marker == u64::MAX {
            let length = r.count()?;
            self.apply_delta(r.take(length)?)?;
        } else {
            // Checkpoints written before compact mutable payloads remain readable.
            let n = usize::try_from(marker).map_err(|_| bad())?;
            if n > r.0.len() {
                return Err(bad());
            }
            for _ in 0..n {
                let id = r.string()?;
                let date = r.i64()?;
                let len = r.u32()?;
                let dead = r.byte()?;
                if dead > 1 {
                    return Err(bad());
                }
                let meta = Meta {
                    date,
                    len,
                    dead: dead != 0,
                };
                self.include(meta);
                self.mem.deleted += dead as usize;
                self.mem.ids.push(id);
                self.mem.meta.push(meta);
            }
            let terms = r.count()?;
            for _ in 0..terms {
                let term = r.string()?;
                let count = r.count()?;
                if count > r.0.len() / 8 {
                    return Err(bad());
                }
                let mut postings = Vec::with_capacity(count);
                for _ in 0..count {
                    let doc = r.u32()?;
                    let pos = r.u32()?;
                    if doc as usize >= n {
                        return Err(bad());
                    }
                    postings.push((doc, pos));
                }
                if self.mem.terms.insert(term, postings).is_some() {
                    return Err(bad());
                }
            }
        }
        self.log = Some(r.u64()?);
        self.next = self.next.max(self.log.unwrap().saturating_add(1));
        self.checkpoint = false;
        if !r.0.is_empty() {
            return Err(bad());
        }
        Ok(())
    }
}

fn remove(path: &Path) -> Result<()> {
    if fs::symlink_metadata(path)?.file_type().is_dir() {
        fs::remove_dir_all(path)?;
    } else {
        fs::remove_file(path)?;
    }
    Ok(())
}
fn bad() -> Error {
    Error::Index("invalid live manifest".into())
}
fn put_u64(b: &mut Vec<u8>, n: u64) {
    b.extend_from_slice(&n.to_le_bytes());
}
fn put_i64(b: &mut Vec<u8>, n: i64) {
    b.extend_from_slice(&n.to_le_bytes());
}
fn put_u32(b: &mut Vec<u8>, n: u32) {
    b.extend_from_slice(&n.to_le_bytes());
}
#[cfg(test)]
fn put_str(b: &mut Vec<u8>, s: &str) {
    put_u64(b, s.len() as u64);
    b.extend_from_slice(s.as_bytes());
}
fn put_var(b: &mut Vec<u8>, mut n: u64) {
    while n >= 128 {
        b.push(n as u8 | 0x80);
        n >>= 7;
    }
    b.push(n as u8);
}
fn put_var_str(b: &mut Vec<u8>, s: &str) {
    put_var(b, s.len() as u64);
    b.extend_from_slice(s.as_bytes());
}
struct Input<'a>(&'a [u8]);
impl<'a> Input<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.0.len() {
            return Err(bad());
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn var(&mut self) -> Result<u64> {
        let mut n = 0u64;
        for shift in (0..=63).step_by(7) {
            let b = self.byte()?;
            if shift == 63 && b > 1 {
                return Err(bad());
            }
            n |= u64::from(b & 127) << shift;
            if b & 128 == 0 {
                return Ok(n);
            }
        }
        Err(bad())
    }
    fn var_count(&mut self) -> Result<usize> {
        let n = usize::try_from(self.var()?).map_err(|_| bad())?;
        if n > self.0.len() {
            return Err(bad());
        }
        Ok(n)
    }
    fn var_string(&mut self) -> Result<String> {
        let n = self.var_count()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| bad())
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn count(&mut self) -> Result<usize> {
        let n = usize::try_from(self.u64()?).map_err(|_| bad())?;
        if n > self.0.len() {
            return Err(bad());
        }
        Ok(n)
    }
    fn string(&mut self) -> Result<String> {
        let n = self.count()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| bad())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    fn dir() -> PathBuf {
        std::env::temp_dir().join(format!(
            "live-engine-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }
    #[test]
    fn compact_delta_roundtrip_and_every_torn_byte() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.add("base", "onlybase", i64::MIN).unwrap();
        s.commit().unwrap();
        s.add("first", "écho first first", i64::MAX).unwrap();
        s.commit().unwrap();
        let log = s.log_path(s.log.unwrap());
        let prefix = fs::read(&log).unwrap();
        s.delete("base").unwrap();
        s.add("first", "replacement", -1).unwrap();
        let text = format!("{} marker", "word ".repeat(260));
        s.add("tail", &text, i64::MIN).unwrap();
        s.add("", "", 0).unwrap();
        s.commit().unwrap();
        let full = fs::read(&log).unwrap();
        let expected_ids = s.mem.ids.clone();
        let expected_meta: Vec<_> = s.mem.meta.iter().map(|m| (m.date, m.len, m.dead)).collect();
        let expected_terms = s.mem.terms.clone();
        let expected_stats = s.stats;
        drop(s);
        for cut in prefix.len()..full.len() {
            fs::write(&log, &full[..cut]).unwrap();
            let recovered = State::open(&path).unwrap();
            assert_eq!(
                recovered.stats,
                Stats {
                    documents: 2,
                    words: 4
                },
                "cut {cut}"
            );
            assert_eq!(
                recovered.mem.terms.get("first").unwrap(),
                &vec![(1, 1), (1, 2)]
            );
        }
        fs::write(&log, &full).unwrap();
        let recovered = State::open(&path).unwrap();
        assert_eq!(recovered.stats, expected_stats);
        assert_eq!(recovered.mem.ids, expected_ids);
        assert_eq!(
            recovered
                .mem
                .meta
                .iter()
                .map(|m| (m.date, m.len, m.dead))
                .collect::<Vec<_>>(),
            expected_meta
        );
        assert_eq!(recovered.mem.terms, expected_terms);
        drop(recovered);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn legacy_and_compact_frames_can_share_a_log() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.commit().unwrap();
        let mut old = Vec::new();
        put_u64(&mut old, 0);
        put_u64(&mut old, 1);
        put_str(&mut old, "legacy");
        put_i64(&mut old, -3);
        put_u32(&mut old, 1);
        old.push(0);
        put_u64(&mut old, 1);
        put_str(&mut old, "word");
        put_u64(&mut old, 1);
        put_u32(&mut old, 0);
        put_u32(&mut old, 0);
        let log = s.log_path(s.log.unwrap());
        let len = (old.len() as u64).to_le_bytes();
        let mut frame = Vec::new();
        frame.extend_from_slice(&len);
        frame.extend_from_slice(&old);
        frame.extend_from_slice(&len);
        // Compact version 1 used fixed-width signed dates.
        let mut v1 = Vec::new();
        put_u64(&mut v1, u64::MAX);
        put_var(&mut v1, 0);
        put_var(&mut v1, 1);
        put_var_str(&mut v1, "middle");
        put_i64(&mut v1, i64::MIN);
        put_var(&mut v1, 1);
        v1.push(0);
        put_u64(&mut v1, 1);
        put_var_str(&mut v1, "word");
        put_var(&mut v1, 1);
        put_var(&mut v1, 0);
        put_var(&mut v1, 0);
        let len = (v1.len() as u64).to_le_bytes();
        frame.extend_from_slice(&len);
        frame.extend_from_slice(&v1);
        frame.extend_from_slice(&len);
        fs::write(&log, frame).unwrap();
        drop(s);
        let mut s = State::open(&path).unwrap();
        assert_eq!(s.mem.meta[1].date, i64::MIN);
        s.add("new", "word word", 5).unwrap();
        s.commit().unwrap();
        drop(s);
        let s = State::open(&path).unwrap();
        assert_eq!(
            s.stats,
            Stats {
                documents: 3,
                words: 4
            }
        );
        assert_eq!(
            s.mem.terms.get("word").unwrap(),
            &vec![(0, 0), (1, 0), (2, 0), (2, 1)]
        );
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn varint_boundaries_and_invalid_encodings() {
        for n in [0, 1, 127, 128, 16383, 16384, u32::MAX as u64, u64::MAX] {
            let mut bytes = Vec::new();
            put_var(&mut bytes, n);
            let mut r = Input(&bytes);
            assert_eq!(r.var().unwrap(), n);
            assert!(r.0.is_empty());
            for i in 0..bytes.len() - 1 {
                assert!(Input(&bytes[..i]).var().is_err());
            }
        }
        assert!(Input(&[0xff; 10]).var().is_err());
        assert!(
            Input(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 2])
                .var()
                .is_err()
        );
    }
    #[test]
    fn reopened_moderate_segments_restore_bounded_lookup() {
        for count in [255, 256] {
            let path = dir();
            let mut s = State::open(&path).unwrap();
            for i in 0..count {
                s.add(&format!("id{i}"), "uncommon words", i as i64)
                    .unwrap();
            }
            s.merge().unwrap();
            s.commit().unwrap();
            drop(s);
            let s = State::open(&path).unwrap();
            assert_eq!(s.segments.len(), 1);
            let reader = &s.segments[0].reader;
            assert_eq!(reader.terms_accelerated(), count >= 256);
            assert!(reader.term("uncommon").is_some());
            assert!(reader.term("missing").is_none());
            assert_eq!(s.view().stats.documents, count as u64);
            drop(s);
            fs::remove_dir_all(path).unwrap();
        }
    }
    #[test]
    fn committed_memory_and_replacement_survive_reopen() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.add("a", "first words", -4).unwrap();
        s.add("b", "", 7).unwrap();
        s.commit().unwrap();
        s.add("a", "uncommitted", 9).unwrap();
        drop(s);
        let mut s = State::open(&path).unwrap();
        assert_eq!(
            s.view().stats,
            Stats {
                documents: 2,
                words: 2
            }
        );
        assert_eq!(s.view().nonempty, 1);
        assert!(s.delete("a").unwrap());
        assert!(!s.delete("a").unwrap());
        s.add("b", "replacement content here", i64::MIN).unwrap();
        s.commit().unwrap();
        drop(s);
        let s = State::open(&path).unwrap();
        assert_eq!(
            s.view().stats,
            Stats {
                documents: 1,
                words: 3
            }
        );
        assert_eq!(s.view().mem.meta.last().unwrap().date, i64::MIN);
        assert!(!s.view().mem.terms[&crate::index::stem("replacement")].is_empty());
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn generation_recovery_merge_and_purge() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.add("remove-secret-id", &"secretword ".repeat(6000), 12)
            .unwrap();
        s.commit().unwrap();
        assert_eq!(s.view().segments.len(), 1);
        s.add("keep", "other words", 42).unwrap();
        s.merge().unwrap();
        // A merge is not a commit; opening after dropping retains the old generation.
        drop(s);
        let mut s = State::open(&path).unwrap();
        assert_eq!(
            s.view().stats,
            Stats {
                documents: 1,
                words: 6000
            }
        );
        assert!(s.delete("remove-secret-id").unwrap());
        s.add("keep", "other words", 42).unwrap();
        s.purge().unwrap();
        drop(s);
        let s = State::open(&path).unwrap();
        assert_eq!(
            s.view().stats,
            Stats {
                documents: 1,
                words: 2
            }
        );
        assert_eq!(s.view().segments[0].meta[0].date, 42);
        drop(s);
        fn check(path: &Path) {
            for e in fs::read_dir(path).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    check(&p);
                } else {
                    let b = fs::read(p).unwrap();
                    assert!(!b
                        .windows(b"remove-secret-id".len())
                        .any(|w| w == b"remove-secret-id"));
                    assert!(!b.windows(b"secretword".len()).any(|w| w == b"secretword"));
                }
            }
        }
        check(&path);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn merges_discard_obsolete_generations_and_keep_rollback() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.add("id", &"original ".repeat(6000), 1).unwrap();
        s.commit().unwrap();
        let committed = s.segments[0].generation;
        let generation_path = |generation: u64| path.join(format!("{PREFIX}{generation:016x}"));
        let mut previous = None;
        for i in 0..8 {
            s.add("id", &format!("version{i}"), i).unwrap();
            s.merge().unwrap();
            let current = s.segments[0].generation;
            assert!(generation_path(current).exists());
            assert!(generation_path(committed).exists());
            if let Some(old) = previous {
                assert!(!generation_path(old).exists());
            }
            assert_eq!(s.segments[0].reader.id(0).unwrap(), "id");
            assert_eq!(s.segments[0].meta[0].date, i);
            previous = Some(current);
        }
        // Even the no-op path cleans an abandoned generation.
        let orphan = generation_path(0x1000);
        fs::create_dir(&orphan).unwrap();
        s.merge().unwrap();
        assert!(!orphan.exists());
        assert!(s.delete("id").unwrap());
        s.merge().unwrap();
        assert!(!generation_path(previous.unwrap()).exists());
        assert!(generation_path(committed).exists());
        assert_eq!(s.view().stats.documents, 0);
        drop(s);
        let s = State::open(&path).unwrap();
        assert_eq!(
            s.view().stats,
            Stats {
                documents: 1,
                words: 6000
            }
        );
        assert_eq!(s.segments[0].reader.id(0).unwrap(), "id");
        assert_eq!(s.segments[0].meta[0].date, 1);
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn small_spills_preserve_rollback_and_flush_tail_on_commit() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.add("baseline", "original", 1).unwrap();
        s.commit().unwrap();
        let turn = "example ".repeat(150);
        for i in 0..16 {
            s.add(&format!("doc{i}"), &turn, i).unwrap();
        }
        assert_eq!(s.segments.len(), 1);
        assert!(!s.mem.ids.is_empty());
        assert_eq!(s.view().stats.documents, 17);
        // Spill is never a commit: dropping restores only the baseline.
        drop(s);
        let mut s = State::open(&path).unwrap();
        assert_eq!(
            s.view().stats,
            Stats {
                documents: 1,
                words: 1
            }
        );
        for i in 0..16 {
            s.add(&format!("doc{i}"), &turn, i).unwrap();
        }
        s.commit().unwrap();
        assert!(s.mem.ids.is_empty());
        assert!(s.delete("doc1").unwrap());
        drop(s);
        let s = State::open(&path).unwrap();
        assert_eq!(s.view().stats.documents, 17);
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn dirty_small_segment_defers_but_bounds_spills() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        let turn = "word ".repeat(100);
        for i in 0..50 {
            s.add(&format!("old{i}"), &turn, i).unwrap();
        }
        s.commit().unwrap();
        assert!(s.delete("old0").unwrap());
        let generations: Vec<_> = s.segments.iter().map(|seg| seg.generation).collect();
        for i in 0..26 {
            s.add(&format!("new{i}"), &turn, i).unwrap();
        }
        assert_eq!(s.mem.ids.len(), 26);
        assert_eq!(
            s.segments
                .iter()
                .map(|seg| seg.generation)
                .collect::<Vec<_>>(),
            generations
        );
        s.add("new26", &turn, 26).unwrap();
        assert!(s.mem.ids.is_empty());
        drop(s);
        let s = State::open(&path).unwrap();
        assert_eq!(s.view().stats.documents, 50);
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn large_index_keeps_regular_tail_threshold() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.add("large", &"word ".repeat(10_000), 0).unwrap();
        assert!(s.segments.is_empty());
        s.commit().unwrap();
        s.add("tail", &"word ".repeat(2_100), 1).unwrap();
        assert_eq!(s.segments.len(), 1);
        assert_eq!(s.mem.ids.len(), 1);
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn log_partial_frames_are_discarded_before_a_later_commit() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.add("first", "alpha", 1).unwrap();
        s.commit().unwrap();
        s.add("second", "beta beta", 2).unwrap();
        s.delete("first").unwrap();
        s.commit().unwrap();
        let log = s.log_path(s.log.unwrap());
        let frame = fs::read(&log).unwrap();
        drop(s);
        for cut in 0..frame.len() {
            fs::write(&log, &frame[..cut]).unwrap();
            let mut s = State::open(&path).unwrap();
            assert_eq!(
                s.view().stats,
                Stats {
                    documents: 1,
                    words: 1
                },
                "cut {cut}"
            );
            s.add("later", "gamma", 3).unwrap();
            s.commit().unwrap();
            drop(s);
            let s = State::open(&path).unwrap();
            assert_eq!(
                s.view().stats,
                Stats {
                    documents: 2,
                    words: 2
                },
                "cut {cut}"
            );
            assert!(s.mem.terms.contains_key("gamma"));
            drop(s);
        }
        fs::write(&log, &frame).unwrap();
        let s = State::open(&path).unwrap();
        assert_eq!(
            s.view().stats,
            Stats {
                documents: 1,
                words: 2
            }
        );
        assert!(s.mem.meta[0].dead);
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn replay_deletion_with_large_document_number() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        for i in 0..200 {
            s.add(&format!("id{i}"), &"word ".repeat(30), 0).unwrap();
        }
        s.commit().unwrap();
        assert_eq!(s.segments.len(), 1);
        s.delete("id199").unwrap();
        s.commit().unwrap();
        drop(s);
        let s = State::open(&path).unwrap();
        assert_eq!(s.view().stats.documents, 199);
        assert!(s.segments[0].meta[199].dead);
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn purge_removes_old_transaction_log() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.commit().unwrap();
        s.add("privateid", "privateword", 0).unwrap();
        s.commit().unwrap();
        let log = s.log_path(s.log.unwrap());
        assert!(fs::read(&log)
            .unwrap()
            .windows(11)
            .any(|w| w == b"privateword"));
        s.delete("privateid").unwrap();
        s.purge().unwrap();
        assert!(!log.exists());
        drop(s);
        assert_eq!(State::open(&path).unwrap().view().stats.documents, 0);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn purge_removes_torn_log_even_when_merge_is_noop() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.add("kept", &"word ".repeat(6000), 0).unwrap();
        s.commit().unwrap();
        let log = s.log_path(s.log.unwrap());
        drop(s);
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log)
            .unwrap();
        f.write_all(&100u64.to_le_bytes()).unwrap();
        f.write_all(b"tornprivateword").unwrap();
        drop(f);
        let mut s = State::open(&path).unwrap();
        assert_eq!(s.segments.len(), 1);
        assert!(s.mem.ids.is_empty());
        s.purge().unwrap();
        assert!(!log.exists());
        assert_eq!(s.view().stats.documents, 1);
        drop(s);
        assert_eq!(State::open(&path).unwrap().view().stats.documents, 1);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn merge_commit_discards_torn_log_on_clean_segment() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.add("kept", &"word ".repeat(6000), 0).unwrap();
        s.commit().unwrap();
        let log = s.log_path(s.log.unwrap());
        drop(s);
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log)
            .unwrap();
        f.write_all(&100u64.to_le_bytes()).unwrap();
        f.write_all(b"interrupted-secret").unwrap();
        drop(f);
        let mut s = State::open(&path).unwrap();
        assert_eq!(s.segments.len(), 1);
        assert!(s.mem.ids.is_empty());
        s.merge().unwrap();
        s.commit().unwrap();
        assert!(!log.exists());
        assert_eq!(s.view().stats.documents, 1);
        drop(s);
        assert_eq!(State::open(&path).unwrap().view().stats.documents, 1);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn compact_checkpoint_with_dead_records_and_later_delta() {
        let path = dir();
        let mut s = State::open(&path).unwrap();
        s.add("id", "first alpha alpha", i64::MIN).unwrap();
        s.add("id", "second βeta second", i64::MAX).unwrap();
        s.add("gone", "uniquegone", 7).unwrap();
        s.delete("gone").unwrap();
        let expected = s.mem.terms.clone();
        s.commit().unwrap();
        let manifest = fs::read(path.join(MANIFEST)).unwrap();
        assert_eq!(
            u64::from_le_bytes(manifest[16..24].try_into().unwrap()),
            u64::MAX
        );
        drop(s);
        let mut s = State::open(&path).unwrap();
        assert_eq!(s.mem.terms, expected);
        assert_eq!(s.mem.deleted, 2);
        assert_eq!(s.mem.meta[1].date, i64::MAX);
        assert_eq!(
            s.view().stats,
            Stats {
                documents: 1,
                words: 3
            }
        );
        s.add("new", "second omega", -1).unwrap();
        s.delete("id").unwrap();
        s.commit().unwrap();
        drop(s);
        let s = State::open(&path).unwrap();
        assert_eq!(
            s.view().stats,
            Stats {
                documents: 1,
                words: 2
            }
        );
        assert_eq!(s.mem.terms["second"], vec![(1, 0), (1, 2), (3, 0)]);
        assert_eq!(s.mem.deleted, 3);
        assert_eq!(s.mem.meta[3].date, -1);
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn legacy_checkpoint_still_opens() {
        let path = dir();
        fs::create_dir_all(&path).unwrap();
        let mut bytes = MAGIC.to_vec();
        put_u64(&mut bytes, 0);
        put_u64(&mut bytes, 1);
        put_str(&mut bytes, "old");
        put_i64(&mut bytes, -4);
        put_u32(&mut bytes, 2);
        bytes.push(0);
        put_u64(&mut bytes, 1);
        put_str(&mut bytes, "word");
        put_u64(&mut bytes, 2);
        put_u32(&mut bytes, 0);
        put_u32(&mut bytes, 0);
        put_u32(&mut bytes, 0);
        put_u32(&mut bytes, 1);
        put_u64(&mut bytes, 0);
        fs::write(path.join(MANIFEST), bytes).unwrap();
        let s = State::open(&path).unwrap();
        assert_eq!(
            s.view().stats,
            Stats {
                documents: 1,
                words: 2
            }
        );
        assert_eq!(s.mem.terms["word"], vec![(0, 0), (0, 1)]);
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
    #[test]
    fn stale_generation_and_temp_are_removed() {
        let path = dir();
        fs::create_dir_all(path.join("live-segment-0000000000000030")).unwrap();
        fs::write(path.join(TEMP), b"incomplete").unwrap();
        for name in [
            "live-segment-30",
            "live-segment-000000000000003A",
            "live-segment-00000000000000300",
        ] {
            fs::create_dir(path.join(name)).unwrap();
        }
        let s = State::open(&path).unwrap();
        assert!(!path.join(TEMP).exists());
        assert!(!path.join("live-segment-0000000000000030").exists());
        assert_eq!(s.next, 49);
        for name in [
            "live-segment-30",
            "live-segment-000000000000003A",
            "live-segment-00000000000000300",
        ] {
            assert!(path.join(name).exists());
        }
        drop(s);
        fs::remove_dir_all(path).unwrap();
    }
}
