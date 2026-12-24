//! Immutable streaming store. Tables and posting streams live in the caller's
//! staging directory; `store.complete` is written last with exact stream lengths.
mod post;
mod prefix_names;
mod tables;

use crate::index::{Error, Result};
pub(in crate::index) use post::Cursor;
use post::PostWriter;
use std::io::Write;
use std::path::Path;
use tables::{Bytes, Tables, TablesWriter};

fn invalid(message: &str) -> Error {
    Error::Index(message.into())
}

pub(in crate::index) struct Writer {
    dir: std::path::PathBuf,
    tables: TablesWriter,
    posts: PostWriter,
    current: Option<(String, u64, u64)>,
    documents: u32,
    nonempty: u32,
    terms_started: bool,
    previous_doc: Option<u32>,
    collection_set: bool,
    term_count: u32,
    words: u64,
    id_bytes: u64,
    word_bytes: u64,
}
impl Writer {
    pub(in crate::index) fn create(dir: &Path) -> Result<Self> {
        match std::fs::remove_file(dir.join("store.complete")) {
            Ok(()) => (),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
        Ok(Self {
            dir: dir.to_owned(),
            tables: TablesWriter::create(dir)?,
            posts: PostWriter::create(dir)?,
            current: None,
            documents: 0,
            nonempty: 0,
            terms_started: false,
            previous_doc: None,
            collection_set: false,
            term_count: 0,
            words: 0,
            id_bytes: 0,
            word_bytes: 0,
        })
    }
    pub(in crate::index) fn doc(&mut self, id: &str, len: u32) -> Result<()> {
        if self.terms_started {
            return Err(invalid("document after term"));
        }
        self.tables.doc(id, len)?;
        self.documents += 1;
        self.nonempty += u32::from(len != 0);
        self.words += len as u64;
        self.id_bytes += id.len() as u64;
        Ok(())
    }
    fn end_term(&mut self) -> Result<()> {
        if let Some((word, post, skip)) = self.current.take() {
            let df = self.posts.end()?;
            self.tables.term(&word, post, skip, df)?;
        }
        Ok(())
    }
    pub(in crate::index) fn begin_term(&mut self, word: &str) -> Result<()> {
        if let Some((previous, _, _)) = &self.current {
            if word <= previous.as_str() {
                return Err(invalid("terms not strictly ordered"));
            }
        }
        self.end_term()?;
        if !self.collection_set {
            self.collection_set = true;
            self.posts.set_collection(self.words, self.nonempty);
            self.posts.set_document_count(self.documents);
        }
        self.term_count += 1;
        self.word_bytes += word.len() as u64;
        self.terms_started = true;
        self.previous_doc = None;
        let (p, s) = self.posts.start();
        self.current = Some((word.to_owned(), p, s));
        Ok(())
    }
    pub(in crate::index) fn posting(&mut self, doc: u32, positions: &[u32]) -> Result<()> {
        if self.current.is_none()
            || doc >= self.documents
            || self.previous_doc.is_some_and(|p| doc <= p)
            || positions.is_empty()
            || positions.len() > u32::MAX as usize
            || positions.windows(2).any(|p| p[0] >= p[1])
        {
            return Err(invalid("invalid posting"));
        }
        self.posts.push(doc, positions)?;
        self.previous_doc = Some(doc);
        Ok(())
    }
    pub(in crate::index) fn finish(mut self) -> Result<()> {
        self.end_term()?;
        self.posts.finish()?;
        self.tables.finish()?;
        let p = std::fs::metadata(self.dir.join("posts"))?.len();
        let s = std::fs::metadata(self.dir.join("skips"))?.len();
        let mut marker = std::fs::File::create(self.dir.join("store.complete"))?;
        marker.write_all(b"STORE\0\0\x04")?;
        marker.write_all(&p.to_le_bytes())?;
        marker.write_all(&s.to_le_bytes())?;
        marker.flush()?;
        Ok(())
    }
}

pub(in crate::index) struct Reader {
    tables: Tables,
    posts: Bytes,
    skips: Bytes,
    term_index: Option<Box<[u64]>>,
}
impl Reader {
    pub(in crate::index) fn open(dir: &Path) -> Result<Self> {
        let marker = Bytes::open(&dir.join("store.complete"))?;
        if marker.len() != 24 || &marker[..8] != b"STORE\0\0\x04" {
            return Err(invalid("invalid store marker"));
        }
        let posts = Bytes::open(&dir.join("posts"))?;
        let skips = Bytes::open(&dir.join("skips"))?;
        let p = u64::from_le_bytes(marker[8..16].try_into().unwrap());
        let s = u64::from_le_bytes(marker[16..24].try_into().unwrap());
        if posts.len() as u64 != p || skips.len() as u64 != s {
            return Err(invalid("incomplete posting streams"));
        }
        let tables = Tables::open(dir)?;
        Ok(Self {
            tables,
            posts,
            skips,
            term_index: None,
        })
    }
    pub(in crate::index) fn id(&self, doc: u32) -> Result<String> {
        self.tables.id(doc)
    }
    pub(in crate::index) fn documents(&self) -> u32 {
        self.tables.documents()
    }
    pub(in crate::index) fn len(&self, doc: u32) -> u32 {
        self.tables.len(doc)
    }
    /// Build an optional bounded lookup accelerator for a newly built live segment.
    pub(in crate::index) fn accelerate_terms(&mut self) {
        self.term_index = self.tables.term_index();
    }
    #[cfg(test)]
    pub(in crate::index) fn terms_accelerated(&self) -> bool {
        self.term_index.is_some()
    }
    pub(in crate::index) fn term(&self, word: &str) -> Option<u32> {
        match &self.term_index {
            Some(index) => self.tables.indexed_term(index, word),
            None => self.tables.term(word),
        }
    }
    /// Stream full term names in lexical and term-number order.
    pub(in crate::index) fn terms(&self) -> impl Iterator<Item = (u32, String)> + '_ {
        self.tables.terms()
    }
    pub(in crate::index) fn df(&self, term: u32) -> u32 {
        self.tables.df(term)
    }
    pub(in crate::index) fn cursor(&self, term: u32) -> Cursor<'_> {
        let (p, s, df) = self.tables.meta(term);
        Cursor::new(&self.posts[p as usize..], &self.skips[s as usize..], df)
    }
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
                "search-store-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }
    #[test]
    fn enumerate_terms() {
        for count in [0, 1, 31, 32, 33, 64, 65, 100] {
            let d = Dir::new();
            let mut w = Writer::create(&d.0).unwrap();
            // Neighboring é/ê names share a prefix ending inside a UTF-8 character.
            let mut words: Vec<String> = (0..count).map(|i| format!("é{i:04}")).collect();
            if count >= 2 {
                words[0] = "é".into();
                words[1] = "ê".into();
            }
            words.sort();
            for word in &words {
                w.begin_term(word).unwrap();
            }
            w.finish().unwrap();
            let r = Reader::open(&d.0).unwrap();
            let actual: Vec<_> = r.terms().collect();
            let expected: Vec<_> = words
                .iter()
                .enumerate()
                .map(|(i, s)| (i as u32, s.clone()))
                .collect();
            assert_eq!(actual, expected);
            for (number, word) in actual {
                assert_eq!(r.term(&word), Some(number));
            }
        }
    }
    #[test]
    fn empty_and_incomplete() {
        let d = Dir::new();
        assert!(matches!(Reader::open(&d.0), Err(Error::Index(_))));
        Writer::create(&d.0).unwrap().finish().unwrap();
        let r = Reader::open(&d.0).unwrap();
        assert_eq!(r.documents(), 0);
        assert_eq!(r.term("a"), None);
        drop(r);
        let marker_path = d.0.join("store.complete");
        let mut marker = std::fs::read(&marker_path).unwrap();
        marker[7] = 1;
        std::fs::write(&marker_path, &marker).unwrap();
        assert!(matches!(Reader::open(&d.0), Err(Error::Index(_))));
        marker[7] = 4;
        std::fs::write(&marker_path, &marker).unwrap();
        std::fs::remove_file(d.0.join("skips")).unwrap();
        assert!(matches!(Reader::open(&d.0), Err(Error::Index(_))));
    }
    #[test]
    fn unique_words_with_large_doc_and_position_gaps_fit_bound() {
        let d = Dir::new();
        let mut w = Writer::create(&d.0).unwrap();
        for _ in 0..200_000 {
            w.doc("", 0).unwrap();
        }
        w.doc("x", 100_000).unwrap();
        let mut name_bytes = 0u64;
        for i in 0..100_000u32 {
            let word = format!("w{i:06}");
            name_bytes += word.len() as u64;
            w.begin_term(&word).unwrap();
            w.posting(200_000, &[i]).unwrap();
        }
        w.finish().unwrap();
        let size: u64 = std::fs::read_dir(&d.0)
            .unwrap()
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum();
        let bound = 250_000 + 8 * 200_001 + 1 + 24 * 100_000 + name_bytes + 65536;
        assert!(size <= bound, "{size} > {bound}");
        let r = Reader::open(&d.0).unwrap();
        let mut p = vec![];
        let c = r.cursor(r.term("w099999").unwrap());
        c.positions(&mut p);
        assert_eq!(c.doc(), 200_000);
        assert_eq!(p, [99_999]);
    }
    #[test]
    fn roundtrip() {
        let d = Dir::new();
        let mut w = Writer::create(&d.0).unwrap();
        for i in 0..300 {
            w.doc(&format!("id{i}"), i + 1).unwrap();
        }
        w.begin_term("a").unwrap();
        assert!(w.doc("late", 0).is_err());
        for i in 0..300 {
            w.posting(i, &[0, 4]).unwrap();
        }
        assert!(w.posting(299, &[1]).is_err());
        assert!(w.begin_term("a").is_err());
        w.begin_term("z").unwrap();
        w.posting(299, &[8]).unwrap();
        w.finish().unwrap();
        let r = Reader::open(&d.0).unwrap();
        assert_eq!(r.id(299).unwrap(), "id299");
        assert_eq!(r.documents(), 300);
        assert_eq!(r.df(r.term("a").unwrap()), 300);
        let mut c = r.cursor(r.term("a").unwrap());
        c.advance(270);
        assert_eq!(c.doc(), 270);
        assert_eq!(c.freq(), 2);
        let mut p = vec![];
        c.positions(&mut p);
        assert_eq!(p, [0, 4]);
        c.advance(300);
        assert_eq!(c.doc(), u32::MAX);
        assert_eq!(r.cursor(r.term("z").unwrap()).doc(), 299);
        drop(r);
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(d.0.join("posts"))
            .unwrap();
        file.set_len(0).unwrap();
        assert!(matches!(Reader::open(&d.0), Err(Error::Index(_))));
    }
}
