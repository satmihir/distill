//! A full-text index that takes additions and deletions while it is searched, and can remove every
//! trace of what was deleted from its files. Words are stemmed and matches ranked by BM25.

mod common;
mod porter;
mod query;
mod storage;
mod store;
mod text;

use common::{Mem, Meta, Segment, View};
pub(crate) use porter::stem;
use std::fmt;
use std::path::Path;

type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub(crate) enum Error {
    Io(std::io::Error),
    /// Query is a query that is not in the query language.
    Query(String),
    /// Index is a folder whose files are not what the index wrote.
    Index(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(error) => write!(f, "{error}"),
            Error::Query(reason) => write!(f, "query: {reason}"),
            Error::Index(reason) => write!(f, "index: {reason}"),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Error::Io(error)
    }
}

/// Stats counts what is in the index, deleted documents left out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stats {
    pub documents: u64,
    pub words: u64,
}

/// Dates is a range of dates, in any unit, both ends included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dates {
    pub from: i64,
    pub to: i64,
}

impl Dates {
    pub const ALL: Dates = Dates {
        from: i64::MIN,
        to: i64::MAX,
    };
}

/// Found is a document that matches a query.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Found {
    pub id: String,
    pub score: f32,
    pub date: i64,
}

/// LiveIndex is one index in a folder. Changes are kept from the next commit on.
pub(crate) struct LiveIndex {
    state: storage::State,
    queries: query::Queries,
}

impl LiveIndex {
    /// Open opens the index in a folder, making an empty one if there is none.
    pub fn open(dir: &Path) -> Result<LiveIndex> {
        Ok(LiveIndex {
            state: storage::State::open(dir)?,
            queries: query::Queries::default(),
        })
    }

    /// Add adds a document, in place of the one with the same ID if there is one.
    pub fn add(&mut self, id: &str, text: &str, date: i64) -> Result<()> {
        self.state.add(id, text, date)
    }

    /// Delete says whether there was a document with this ID. Its words stay in the files until `purge`.
    pub fn delete(&mut self, id: &str) -> Result<bool> {
        self.state.delete(id)
    }

    pub fn commit(&mut self) -> Result<()> {
        self.state.commit()
    }

    /// Purge removes what deleted documents had from every file, and commits.
    pub fn purge(&mut self) -> Result<()> {
        self.state.purge()
    }

    pub fn stats(&self) -> Stats {
        self.state.view().stats
    }

    /// Top gives the best `k` documents with a date in `dates`, best first.
    pub fn top(&mut self, query: &str, k: usize, dates: Dates) -> Result<Vec<Found>> {
        self.queries.top(self.state.view(), query, k, dates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forwards_changes_queries_and_persistence() {
        let dir = std::env::temp_dir().join(format!("search-live-wire-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut index = LiveIndex::open(&dir).unwrap();
        index.add("one", "running cats", 7).unwrap();
        index.add("two", "runs dogs", 9).unwrap();
        assert_eq!(
            index.stats(),
            Stats {
                documents: 2,
                words: 4
            }
        );
        assert_eq!(index.top("run", 9, Dates::ALL).unwrap().len(), 2);
        let found = index.top("cat", 10, Dates { from: 7, to: 7 }).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!((&*found[0].id, found[0].date), ("one", 7));
        index.commit().unwrap();
        index.add("one", "replaced", 10).unwrap();
        assert!(index.delete("two").unwrap());
        assert_eq!(index.top("run", 9, Dates::ALL).unwrap().len(), 0);
        index.state.merge().unwrap();
        drop(index);
        let mut index = LiveIndex::open(&dir).unwrap();
        assert_eq!(index.top("run", 9, Dates::ALL).unwrap().len(), 2);
        assert!(index.delete("one").unwrap());
        index.purge().unwrap();
        drop(index);
        let index = LiveIndex::open(&dir).unwrap();
        assert_eq!(
            index.stats(),
            Stats {
                documents: 1,
                words: 2
            }
        );
        drop(index);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
