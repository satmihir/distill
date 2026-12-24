//! Compact, independently readable document and vocabulary tables.
//!
//! Files are written in a staging directory. `tables.header` is written
//! last and records the exact sizes, so a partial write is not a valid table set.
//! Terms are partitioned into groups of 32. Each fixed 32-byte group header
//! stores 5/6/5-byte bases for name/post/skip, a 6-byte record-stream offset,
//! and four byte widths. Records store little-endian base-relative name/post/
//! skip offsets and absolute df using the group's widths (zero
//! width represents zero). The last group may be short. The common byte prefix
//! of each group is stored once, followed by each name's suffix. The prefix may
//! end within a UTF-8 character; comparisons operate on bytes. All offsets supplied by the posting codec are stored
//! directly; no assumptions are made about its skip format.
//! Atomic publication of the staging directory is the caller's responsibility.
use crate::index::{Error, Result};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::ops::Deref;
use std::path::Path;

// Hash both parts of a compressed name identically to the complete query.
fn term_hash(a: &[u8], b: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &byte in a.iter().chain(b) {
        h = (h ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^ (h >> 33)
}
const MAGIC: &[u8; 8] = b"STBL\0\0\0\x04";
// Each page holds starting ID offsets relative to its first offset. The next
// page's base (or the ID file length) supplies the last document's end.
const DOC_PAGE: usize = 128;
const DOC_HEADER: usize = 16;
const TERM_GROUP: u32 = 32;
const GROUP_SIZE: usize = 32;
const HEADER_SIZE: usize = 64;

fn invalid(s: &str) -> Error {
    Error::Index(s.into())
}
fn fit(n: u64, bytes: usize) -> Result<()> {
    if n >= (1u64 << (bytes * 8)) {
        Err(invalid("table offset too large"))
    } else {
        Ok(())
    }
}
fn put(dst: &mut [u8], n: u64) {
    dst.copy_from_slice(&n.to_le_bytes()[..dst.len()]);
}
fn get(src: &[u8]) -> u64 {
    let mut b = [0; 8];
    b[..src.len()].copy_from_slice(src);
    u64::from_le_bytes(b)
}
fn writer(dir: &Path, name: &str) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(File::create(dir.join(name))?))
}

// 0..=40 are exact. The rest encodes four leading bits after subtracting 24.
fn encode_len(len: u32) -> Result<u8> {
    if len <= 40 {
        return Ok(len as u8);
    }
    let n = len - 24;
    let exp = 31 - n.leading_zeros();
    let value = 40 + (exp - 4) * 8 + ((n >> (exp - 3)) - 8);
    u8::try_from(value).map_err(|_| invalid("document length too large"))
}
pub(super) fn decode_len(code: u8) -> u32 {
    if code <= 40 {
        return code as u32;
    }
    let n = u32::from(code) - 40;
    24 + ((8 + n % 8) << (n / 8 + 1))
}

/// The same document length represented by the on-disk norm code.

pub(super) struct TablesWriter {
    dir: std::path::PathBuf,
    docs: BufWriter<File>,
    ids: BufWriter<File>,
    doc_pages: BufWriter<File>,
    doc_offsets: BufWriter<File>,
    page: [u64; DOC_PAGE],
    page_len: usize,
    offset_bytes: u64,
    terms: BufWriter<File>,
    names: BufWriter<File>,
    groups: BufWriter<File>,
    documents: u32,
    nonempty: u32,
    words: u64,
    id_bytes: u64,
    name_bytes: u64,
    term_count: u32,
    term_bytes: u64,
    group: [[u64; 4]; TERM_GROUP as usize],
    group_len: usize,
    group_names: Vec<Vec<u8>>,
    last_word: String,
}
impl TablesWriter {
    pub(super) fn create(dir: &Path) -> Result<Self> {
        // Remove an old commit marker first, even if a subsequent create fails.
        match std::fs::remove_file(dir.join("tables.header")) {
            Ok(()) => (),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
        Ok(Self {
            dir: dir.to_owned(),
            docs: writer(dir, "tables.docs")?,
            ids: writer(dir, "tables.ids")?,
            doc_pages: writer(dir, "tables.doc_pages")?,
            doc_offsets: writer(dir, "tables.doc_offsets")?,
            page: [0; DOC_PAGE],
            page_len: 0,
            offset_bytes: 0,
            terms: writer(dir, "tables.terms")?,
            names: writer(dir, "tables.names")?,
            groups: writer(dir, "tables.groups")?,
            documents: 0,
            nonempty: 0,
            words: 0,
            id_bytes: 0,
            name_bytes: 0,
            term_count: 0,
            term_bytes: 0,
            group: [[0; 4]; TERM_GROUP as usize],
            group_len: 0,
            group_names: Vec::with_capacity(32),
            last_word: String::new(),
        })
    }
    pub(super) fn doc(&mut self, id: &str, len: u32) -> Result<()> {
        let norm = encode_len(len)?;
        let end = self
            .id_bytes
            .checked_add(id.len() as u64)
            .ok_or_else(|| invalid("IDs too large"))?;
        let count = self
            .documents
            .checked_add(1)
            .ok_or_else(|| invalid("too many documents"))?;
        let words = self
            .words
            .checked_add(u64::from(len))
            .ok_or_else(|| invalid("too many words"))?;
        self.page[self.page_len] = self.id_bytes;
        self.page_len += 1;
        if self.page_len == DOC_PAGE {
            self.flush_doc_page()?;
        }
        self.docs.write_all(&[norm])?;
        self.ids.write_all(id.as_bytes())?;
        self.id_bytes = end;
        self.documents = count;
        self.words = words;
        if len != 0 {
            self.nonempty += 1;
        }
        Ok(())
    }
    fn flush_doc_page(&mut self) -> Result<()> {
        if self.page_len == 0 {
            return Ok(());
        }
        let base = self.page[0];
        let max = self.page[self.page_len - 1] - base;
        let width = ((64 - max.leading_zeros() as usize) + 7) / 8;
        fit(self.offset_bytes, 7)?;
        let mut header = [0; DOC_HEADER];
        put(&mut header[..8], base);
        put(&mut header[8..15], self.offset_bytes);
        header[15] = width as u8;
        self.doc_pages.write_all(&header)?;
        for &offset in &self.page[..self.page_len] {
            self.doc_offsets
                .write_all(&(offset - base).to_le_bytes()[..width])?;
        }
        self.offset_bytes += (self.page_len * width) as u64;
        self.page_len = 0;
        Ok(())
    }
    pub(super) fn term(&mut self, word: &str, post: u64, skip: u64, df: u32) -> Result<()> {
        if self.term_count != 0 && word <= self.last_word.as_str() {
            return Err(invalid("terms not strictly ordered"));
        }
        fit(post, 6)?;
        fit(skip, 5)?;
        let count = self
            .term_count
            .checked_add(1)
            .ok_or_else(|| invalid("too many terms"))?;
        self.group_names.push(word.as_bytes().to_vec());
        self.group[self.group_len] = [0, post, skip, u64::from(df)];
        self.group_len += 1;
        if self.group_len == TERM_GROUP as usize {
            self.flush_group()?;
        }
        self.term_count = count;
        self.last_word.clear();
        self.last_word.push_str(word);
        Ok(())
    }
    fn flush_group(&mut self) -> Result<()> {
        if self.group_len == 0 {
            return Ok(());
        }
        let ends = [
            self.group_names[0].as_slice(),
            self.group_names[self.group_len - 1].as_slice(),
        ];
        let prefix = super::prefix_names::shared_prefix(&ends);
        let prefix_u32 = u32::try_from(prefix).map_err(|_| invalid("prefix too long"))?;
        let name_base = self.name_bytes;
        self.names.write_all(&ends[0][..prefix])?;
        self.name_bytes = self
            .name_bytes
            .checked_add(prefix as u64)
            .ok_or_else(|| invalid("vocabulary too large"))?;
        for (i, word) in self.group_names.iter().enumerate() {
            self.group[i][0] = self.name_bytes;
            let suffix = &word[prefix..];
            self.names.write_all(suffix)?;
            self.name_bytes = self
                .name_bytes
                .checked_add(suffix.len() as u64)
                .ok_or_else(|| invalid("vocabulary too large"))?;
        }
        fit(self.name_bytes, 5)?;
        let records = &self.group[..self.group_len];
        let mut bases = [u64::MAX; 3];
        for rec in records {
            for i in 0..3 {
                bases[i] = bases[i].min(rec[i]);
            }
        }
        let mut widths = [0usize; 4];
        for rec in records {
            for i in 0..4 {
                let value = if i == 0 {
                    rec[i] - name_base
                } else if i < 3 {
                    rec[i] - bases[i]
                } else {
                    rec[i]
                };
                widths[i] = widths[i].max(((64 - value.leading_zeros() as usize) + 7) / 8);
            }
        }
        fit(self.term_bytes, 6)?;
        let mut header = [0u8; GROUP_SIZE];
        put(&mut header[..5], name_base);
        put(&mut header[5..11], bases[1]);
        put(&mut header[11..16], bases[2]);
        put(&mut header[16..22], self.term_bytes);
        for i in 0..4 {
            header[22 + i] = widths[i] as u8;
        }
        header[27..31].copy_from_slice(&prefix_u32.to_le_bytes());
        self.groups.write_all(&header)?;
        for rec in records {
            for i in 0..4 {
                let value = if i == 0 {
                    rec[i] - name_base
                } else if i < 3 {
                    rec[i] - bases[i]
                } else {
                    rec[i]
                };
                self.terms.write_all(&value.to_le_bytes()[..widths[i]])?;
            }
        }
        self.term_bytes += (self.group_len * widths.iter().sum::<usize>()) as u64;
        self.group_names.clear();
        self.group_len = 0;
        Ok(())
    }
    pub(super) fn finish(mut self) -> Result<()> {
        self.flush_group()?;
        self.flush_doc_page()?;
        self.docs.flush()?;
        self.ids.flush()?;
        self.doc_pages.flush()?;
        self.doc_offsets.flush()?;
        self.terms.flush()?;
        self.names.flush()?;
        self.groups.flush()?;
        let mut header = [0; HEADER_SIZE];
        header[..8].copy_from_slice(MAGIC);
        put(&mut header[8..12], self.documents.into());
        put(&mut header[12..16], self.nonempty.into());
        put(&mut header[16..24], self.words);
        put(&mut header[24..28], self.term_count.into());
        put(&mut header[32..40], self.id_bytes);
        put(&mut header[40..48], self.name_bytes);
        put(&mut header[48..56], self.term_bytes);
        put(&mut header[56..64], self.offset_bytes);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.dir.join("tables.header"))?;
        file.write_all(&header)?;
        file.flush()?;
        Ok(())
    }
}

/// Read-only, shared file bytes. Empty files have no mapping. The file may be
/// closed after mmap; the mapping itself keeps the underlying object alive.
pub(super) struct Bytes {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for Bytes {}
unsafe impl Sync for Bytes {}
unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}
impl Bytes {
    pub(super) fn open(path: &Path) -> Result<Self> {
        use std::os::fd::AsRawFd;
        let file = File::open(path).map_err(|e| invalid(&format!("{}: {e}", path.display())))?;
        let len = usize::try_from(file.metadata().map_err(|e| invalid(&e.to_string()))?.len())
            .map_err(|_| invalid("file too large"))?;
        if len > isize::MAX as usize {
            return Err(invalid("file too large"));
        }
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(),
                len,
            });
        }
        // PROT_READ, MAP_PRIVATE, available on Linux and macOS.
        let p = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, file.as_raw_fd(), 0) };
        if p as isize == -1 {
            return Err(invalid(&format!(
                "mmap: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(Self { ptr: p.cast(), len })
    }
}
impl Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl Drop for Bytes {
    fn drop(&mut self) {
        if self.len != 0 {
            unsafe {
                munmap(self.ptr.cast(), self.len);
            }
        }
    }
}

pub(super) struct Tables {
    docs: Bytes,
    ids: Bytes,
    doc_pages: Bytes,
    doc_offsets: Bytes,
    terms: Bytes,
    names: Bytes,
    groups: Bytes,
    documents: u32,
    term_count: u32,
}
impl Tables {
    pub(super) fn open(dir: &Path) -> Result<Self> {
        let header = Bytes::open(&dir.join("tables.header"))?;
        if header.len() != HEADER_SIZE || &header[..8] != MAGIC {
            return Err(invalid("invalid tables header"));
        }
        let documents = get(&header[8..12]) as u32;
        let nonempty = get(&header[12..16]) as u32;
        let term_count = get(&header[24..28]) as u32;
        let docs = Bytes::open(&dir.join("tables.docs"))?;
        let ids = Bytes::open(&dir.join("tables.ids"))?;
        let doc_pages = Bytes::open(&dir.join("tables.doc_pages"))?;
        let doc_offsets = Bytes::open(&dir.join("tables.doc_offsets"))?;
        let terms = Bytes::open(&dir.join("tables.terms"))?;
        let names = Bytes::open(&dir.join("tables.names"))?;
        let groups = Bytes::open(&dir.join("tables.groups"))?;
        if nonempty > documents
            || docs.len() as u64 != u64::from(documents)
            || doc_pages.len() as u64
                != (u64::from(documents) + DOC_PAGE as u64 - 1) / DOC_PAGE as u64
                    * DOC_HEADER as u64
            || doc_offsets.len() as u64 != get(&header[56..64])
            || terms.len() as u64 != get(&header[48..56])
            || ids.len() as u64 != get(&header[32..40])
            || names.len() as u64 != get(&header[40..48])
            || groups.len() as u64 != (u64::from(term_count) + 31) / 32 * GROUP_SIZE as u64
        {
            return Err(invalid("incomplete tables"));
        }
        Ok(Self {
            docs,
            ids,
            doc_pages,
            doc_offsets,
            terms,
            names,
            groups,
            documents,
            term_count,
        })
    }
    pub(super) fn documents(&self) -> u32 {
        self.documents
    }
    pub(super) fn id(&self, doc: u32) -> Result<String> {
        if doc >= self.documents {
            return Err(invalid("invalid document"));
        }
        let a = self.id_offset(doc)?;
        let b = if doc + 1 == self.documents {
            self.ids.len()
        } else {
            self.id_offset(doc + 1)?
        };
        let bytes = self
            .ids
            .get(a..b)
            .ok_or_else(|| invalid("invalid ID offsets"))?;
        Ok(std::str::from_utf8(bytes)
            .map_err(|_| invalid("invalid ID"))?
            .to_owned())
    }
    fn id_offset(&self, doc: u32) -> Result<usize> {
        let page = doc as usize / DOC_PAGE;
        let h = &self.doc_pages[page * DOC_HEADER..][..DOC_HEADER];
        let width = h[15] as usize;
        if width > 8 {
            return Err(invalid("invalid ID offset width"));
        }
        let pos = (get(&h[8..15]) as usize)
            .checked_add((doc as usize % DOC_PAGE) * width)
            .ok_or_else(|| invalid("invalid ID offset"))?;
        let bytes = self
            .doc_offsets
            .get(pos..pos + width)
            .ok_or_else(|| invalid("invalid ID offset"))?;
        let offset = get(&h[..8])
            .checked_add(get(bytes))
            .ok_or_else(|| invalid("invalid ID offset"))?;
        usize::try_from(offset).map_err(|_| invalid("invalid ID offset"))
    }
    pub(super) fn norm_code(&self, doc: u32) -> u8 {
        self.docs[doc as usize]
    }
    pub(super) fn len(&self, doc: u32) -> u32 {
        decode_len(self.norm_code(doc))
    }
    fn field(&self, term: u32, column: usize) -> u64 {
        let g = (term / TERM_GROUP) as usize * GROUP_SIZE;
        let group = &self.groups[g..g + GROUP_SIZE];
        let widths = &group[22..26];
        let stride: usize = widths.iter().map(|&x| x as usize).sum();
        let column_offset: usize = widths[..column].iter().map(|&x| x as usize).sum();
        let i =
            get(&group[16..22]) as usize + (term % TERM_GROUP) as usize * stride + column_offset;
        let base = match column {
            0 => get(&group[..5]),
            1 => get(&group[5..11]),
            2 => get(&group[11..16]),
            _ => 0,
        };
        base + get(&self.terms[i..i + widths[column] as usize])
    }
    fn word_parts(&self, term: u32) -> (&[u8], &[u8]) {
        let group_index = (term / TERM_GROUP) as usize;
        let g = &self.groups[group_index * GROUP_SIZE..][..GROUP_SIZE];
        let base = get(&g[..5]) as usize;
        let prefix = get(&g[27..31]) as usize;
        let a = self.field(term, 0) as usize;
        let b = if term + 1 == self.term_count {
            self.names.len()
        } else if (term + 1) % TERM_GROUP == 0 {
            get(&self.groups[(group_index + 1) * GROUP_SIZE..][..5]) as usize
        } else {
            self.field(term + 1, 0) as usize
        };
        (&self.names[base..base + prefix], &self.names[a..b])
    }
    /// Enumerate the stored names in term-number order without building a dictionary.
    pub(super) fn terms(&self) -> impl Iterator<Item = (u32, String)> + '_ {
        (0..self.term_count).map(|term| {
            let (prefix, suffix) = self.word_parts(term);
            // A group's common byte prefix can end inside a UTF-8 character.
            let mut bytes = Vec::with_capacity(prefix.len() + suffix.len());
            bytes.extend_from_slice(prefix);
            bytes.extend_from_slice(suffix);
            (
                term,
                String::from_utf8(bytes).expect("stored term is UTF-8"),
            )
        })
    }
    // A bounded, transient index only for small live segments. Each slot packs a
    // 32-bit hash tag and a term number; full names are checked on a tag match.
    pub(super) fn term_index(&self) -> Option<Box<[u64]>> {
        if self.term_count == 0 || self.term_count > 32768 {
            return None;
        }
        let size = (self.term_count as usize * 2).next_power_of_two();
        let mut slots = vec![u64::MAX; size].into_boxed_slice();
        for term in 0..self.term_count {
            let (a, b) = self.word_parts(term);
            let hash = term_hash(a, b);
            let mut i = hash as usize & (size - 1);
            while slots[i] != u64::MAX {
                i = (i + 1) & (size - 1);
            }
            slots[i] = (hash & 0xffff_ffff_0000_0000) | u64::from(term);
        }
        Some(slots)
    }
    pub(super) fn indexed_term(&self, slots: &[u64], word: &str) -> Option<u32> {
        let hash = term_hash(word.as_bytes(), &[]);
        let mut i = hash as usize & (slots.len() - 1);
        loop {
            let slot = slots[i];
            if slot == u64::MAX {
                return None;
            }
            if (slot ^ hash) >> 32 == 0 {
                let term = slot as u32;
                let (a, b) = self.word_parts(term);
                if super::prefix_names::compare(a, b, word.as_bytes()).is_eq() {
                    return Some(term);
                }
            }
            i = (i + 1) & (slots.len() - 1);
        }
    }
    pub(super) fn term(&self, word: &str) -> Option<u32> {
        let mut lo = 0;
        let mut hi = self.term_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (prefix, suffix) = self.word_parts(mid);
            match super::prefix_names::compare(prefix, suffix, word.as_bytes()) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }
    pub(super) fn meta(&self, term: u32) -> (u64, u64, u32) {
        assert!(term < self.term_count);
        (
            self.field(term, 1),
            self.field(term, 2),
            self.field(term, 3) as u32,
        )
    }
    pub(super) fn df(&self, term: u32) -> u32 {
        assert!(term < self.term_count);
        self.field(term, 3) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    struct Temp(std::path::PathBuf);
    impl Temp {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "search-tables-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }
    #[test]
    fn accelerated_dictionary_matches_binary_search() {
        for count in [0, 1, 31, 32, 33, 512, 8192, 8193, 32768, 32769] {
            let dir = Temp::new();
            let mut w = TablesWriter::create(&dir.0).unwrap();
            let mut words: Vec<_> = (0..count).map(|i| format!("é{i:05}界")).collect();
            words.sort();
            for word in &words {
                w.term(word, 0, 0, 1).unwrap();
            }
            w.finish().unwrap();
            let t = Tables::open(&dir.0).unwrap();
            let index = t.term_index();
            assert_eq!(index.is_some(), count > 0 && count <= 32768);
            if let Some(index) = index {
                for word in &words {
                    assert_eq!(t.indexed_term(&index, word), t.term(word));
                }
                for i in 0..count + 100 {
                    let word = format!("é{i:05}異");
                    assert_eq!(t.indexed_term(&index, &word), None);
                }
                // Even a deliberately forged matching tag cannot match another name.
                let word = "not-present";
                let h = term_hash(word.as_bytes(), &[]);
                let mut forged = vec![u64::MAX; 4];
                forged[h as usize & 3] = (h & 0xffff_ffff_0000_0000) | 0;
                assert_eq!(t.indexed_term(&forged, word), None);
            }
        }
    }
    #[test]
    fn prefix_groups_with_utf8_and_long_words() {
        let dir = Temp::new();
        let mut w = TablesWriter::create(&dir.0).unwrap();
        let mut words: Vec<String> = (0..80).map(|i| format!("a{:04}", i)).collect();
        words.extend([
            "é".to_owned(),
            "ê".to_owned(),
            format!("z{}", "a".repeat(254)),
            format!("z{}b", "a".repeat(254)),
        ]);
        words.sort();
        for (i, word) in words.iter().enumerate() {
            w.term(word, i as u64, 0, 1).unwrap();
        }
        w.finish().unwrap();
        let t = Tables::open(&dir.0).unwrap();
        for (i, word) in words.iter().enumerate() {
            assert_eq!(t.term(word), Some(i as u32));
        }
        for word in ["", "a0000extra", "a007x", "ë", "🙂"] {
            assert_eq!(t.term(word), None);
        }
        drop(t);
        let mut h = std::fs::read(dir.0.join("tables.header")).unwrap();
        h[7] = 2;
        std::fs::write(dir.0.join("tables.header"), h).unwrap();
        assert!(Tables::open(&dir.0).is_err());
        let dir = Temp::new();
        let mut w = TablesWriter::create(&dir.0).unwrap();
        for word in ["é", "ê"] {
            w.term(word, 0, 0, 1).unwrap();
        }
        w.finish().unwrap();
        let t = Tables::open(&dir.0).unwrap();
        assert_eq!(t.term("é"), Some(0));
        assert_eq!(t.term("ê"), Some(1));
        assert_eq!(t.term("ë"), None);
    }
    #[test]
    fn empty_and_truncated() {
        let dir = Temp::new();
        assert!(Tables::open(&dir.0).is_err());
        TablesWriter::create(&dir.0).unwrap().finish().unwrap();
        let t = Tables::open(&dir.0).unwrap();
        assert_eq!(t.documents(), 0);
        assert_eq!(t.term("a"), None);
        assert!(t.id(0).is_err());
        drop(t);
        OpenOptions::new()
            .write(true)
            .open(dir.0.join("tables.docs"))
            .unwrap()
            .set_len(1)
            .unwrap();
        assert!(matches!(Tables::open(&dir.0), Err(Error::Index(_))));
    }
    #[test]
    fn roundtrip() {
        let dir = Temp::new();
        let mut w = TablesWriter::create(&dir.0).unwrap();
        let long = "🙂x".repeat(100_000);
        w.doc("", 0).unwrap();
        w.doc(&long, 41).unwrap();
        w.doc("last", 1000).unwrap();
        w.doc("last", 0).unwrap();
        w.term("a", 12, 0, 2).unwrap();
        w.term("aa", 1 << 35, 0, 1).unwrap();
        w.term("é", 99, 0, 3).unwrap();
        w.finish().unwrap();
        let t = Tables::open(&dir.0).unwrap();
        assert_eq!(t.documents(), 4);
        assert_eq!(t.id(0).unwrap(), "");
        assert_eq!(t.id(1).unwrap(), long);
        assert_eq!(t.id(2).unwrap(), "last");
        assert_eq!(t.id(3).unwrap(), "last");
        assert!(t.id(4).is_err());
        assert_eq!((t.len(0), t.len(1), t.len(2)), (0, 40, 984));
        assert_eq!(t.term("a"), Some(0));
        assert_eq!(t.term("aa"), Some(1));
        assert_eq!(t.term("é"), Some(2));
        for word in ["", "A", "ab", "z", "ê"] {
            assert_eq!(t.term(word), None);
        }
        assert_eq!(t.meta(1), (1 << 35, 0, 1));
        assert_eq!(t.df(2), 3);
    }
    #[test]
    fn document_pages_and_sentinel() {
        for count in [0, 1, 127, 128, 129, 255, 256, 257, 390] {
            let dir = Temp::new();
            let mut w = TablesWriter::create(&dir.0).unwrap();
            let ids: Vec<String> = (0..count)
                .map(|i| match i {
                    0..=127 => String::new(),
                    128 | 255 => "🙂界".repeat(100_000),
                    _ if i % 3 == 0 => "repeated".into(),
                    _ => format!("id-{i}"),
                })
                .collect();
            for (i, id) in ids.iter().enumerate() {
                w.doc(id, if i % 2 == 0 { 0 } else { 41 }).unwrap();
            }
            w.finish().unwrap();
            let t = Tables::open(&dir.0).unwrap();
            for (i, id) in ids.iter().enumerate() {
                assert_eq!(&t.id(i as u32).unwrap(), id);
                assert_eq!(t.len(i as u32), if i % 2 == 0 { 0 } else { 40 });
            }
            assert!(t.id(count as u32).is_err());
        }
        for name in [
            "tables.docs",
            "tables.doc_pages",
            "tables.doc_offsets",
            "tables.ids",
        ] {
            let dir = Temp::new();
            let mut w = TablesWriter::create(&dir.0).unwrap();
            for _ in 0..130 {
                w.doc("id", 0).unwrap();
            }
            w.finish().unwrap();
            let f = OpenOptions::new()
                .write(true)
                .open(dir.0.join(name))
                .unwrap();
            f.set_len(f.metadata().unwrap().len() - 1).unwrap();
            assert!(Tables::open(&dir.0).is_err(), "{name}");
        }
    }
    #[test]
    fn group_bases_and_large_pairs() {
        let dir = Temp::new();
        let mut w = TablesWriter::create(&dir.0).unwrap();
        let mut skip = 0u64;
        for i in 0..70u32 {
            let df = if i == 10 {
                1 << 19
            } else if i % 3 == 0 {
                257
            } else {
                1
            };
            w.term(&format!("{i:03}"), u64::from(i), skip, df).unwrap();
            skip += u64::from(df.saturating_sub(1) / 128) * 16;
        }
        w.finish().unwrap();
        let t = Tables::open(&dir.0).unwrap();
        let mut skip = 0;
        for i in 0..70u32 {
            let df = if i == 10 {
                1 << 19
            } else if i % 3 == 0 {
                257
            } else {
                1
            };
            assert_eq!(t.term(&format!("{i:03}")), Some(i));
            assert_eq!(t.meta(i), (u64::from(i), skip, df));
            skip += u64::from(df.saturating_sub(1) / 128) * 16;
        }
    }
    #[test]
    fn million_terms_random_access_and_unicode() {
        let dir = Temp::new();
        let mut w = TablesWriter::create(&dir.0).unwrap();
        for i in 0..1_000_000u32 {
            let word = format!("word{i:07}");
            let post = (1u64 << 31) + u64::from(i) * 301;
            let skip = (1u64 << 32) + u64::from(i) * 13;
            w.term(&word, post, skip, i % 10_001 + 1).unwrap();
        }
        let unicode = "𐐀".repeat(255);
        w.term(&unicode, 1 << 40, 1 << 39, u32::MAX).unwrap();
        w.finish().unwrap();
        let t = Tables::open(&dir.0).unwrap();
        let mut state = 19u32;
        for _ in 0..20_000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let i = state % 1_000_000;
            assert_eq!(t.term(&format!("word{i:07}")), Some(i));
            assert_eq!(t.df(i), i % 10_001 + 1);
            assert_eq!(
                t.meta(i),
                (
                    (1u64 << 31) + u64::from(i) * 301,
                    (1u64 << 32) + u64::from(i) * 13,
                    i % 10_001 + 1
                )
            );
        }
        assert_eq!(t.term(&unicode), Some(1_000_000));
        assert_eq!(t.meta(1_000_000), (1 << 40, 1 << 39, u32::MAX));
        assert_eq!(t.term("word1000000"), None);
    }
    #[test]
    fn truncated_term_files_are_rejected() {
        for name in ["tables.groups", "tables.terms", "tables.names"] {
            let dir = Temp::new();
            let mut w = TablesWriter::create(&dir.0).unwrap();
            for i in 0..35 {
                w.term(&format!("word{i:03}"), i * 300, i * 17, i as u32 + 1)
                    .unwrap();
            }
            w.finish().unwrap();
            let file = OpenOptions::new()
                .write(true)
                .open(dir.0.join(name))
                .unwrap();
            let size = file.metadata().unwrap().len();
            assert!(size > 0);
            file.set_len(size - 1).unwrap();
            assert!(
                matches!(Tables::open(&dir.0), Err(Error::Index(_))),
                "{name}"
            );
        }
    }
    #[test]
    fn norm_matches_definition() {
        for n in (0u32..100_000).chain([u32::MAX / 2, 1 << 31]) {
            let expected = if n <= 40 {
                n
            } else {
                let v = n - 24;
                let shift = (31 - v.leading_zeros()).saturating_sub(3);
                (v >> shift << shift) + 24
            };
            assert_eq!(decode_len(encode_len(n).unwrap()), expected, "{n}");
        }
    }
}
