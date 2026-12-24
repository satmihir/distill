use crate::error::Error;
use crate::index::{Dates, LiveIndex};
use crate::rank;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

/// CANDIDATES is how many turns the index offers for ranking, whatever the size of the history.
const CANDIDATES: usize = 600;

/// Role says who a turn's words are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    User,
    Assistant,
}

/// Turn is one thing that was said.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Turn {
    /// id is the caller's own, and names no other turn of any session.
    pub id: String,
    pub session: String,
    pub role: Role,
    /// at_ms is when it was said, in milliseconds since 1970.
    pub at_ms: i64,
    pub text: String,
}

/// Search says what to look for. Without a query it finds nothing.
#[derive(Clone, Copy, Debug)]
pub struct Search<'a> {
    pub query: &'a str,
    /// since_ms and until_ms bound when a turn was said, both ends included.
    pub since_ms: Option<i64>,
    pub until_ms: Option<i64>,
    /// except leaves one session out, such as the one that is asking.
    pub except: Option<&'a str>,
    pub limit: usize,
}

/// Found is a turn that bears on a search. Scores compare only within one search.
#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    pub turn: Turn,
    pub score: f32,
}

/// History is everything that was said, in one folder that one History at a time has open.
///
/// `turns.jsonl` is the truth and has a line for each turn. The index is made from it, and is made
/// again whenever the two disagree.
pub struct History {
    dir: PathBuf,
    log: File,
    /// end is the length of the log.
    end: u64,
    /// entries has one for each line of the log. Its position is the turn's ID in the index.
    entries: Vec<Entry>,
    by_id: HashMap<String, usize>,
    /// last has the latest entry of each session.
    last: HashMap<String, usize>,
    forgotten: HashSet<String>,
    index: LiveIndex,
    _lock: File,
}

/// Entry is where a turn's line is in the log. A forgotten turn's line is blank.
struct Entry {
    offset: u64,
    bytes: usize,
    forgotten: bool,
    /// before and after are the turns said next to this one in its session.
    before: Option<usize>,
    after: Option<usize>,
}

impl History {
    /// Open opens the history in a folder, making an empty one if there is none, and finishes
    /// forgetting that was cut short.
    pub fn open(dir: impl Into<PathBuf>) -> Result<History, Error> {
        let dir = dir.into();
        DirBuilder::new().recursive(true).mode(0o700).create(&dir)?;
        let lock = private().write(true).open(dir.join("lock"))?;
        lock.try_lock()
            .map_err(|_| Error::Store(format!("{} is open elsewhere", dir.display())))?;
        let log = private()
            .read(true)
            .write(true)
            .open(dir.join("turns.jsonl"))?;
        let forgotten = lines(&dir.join("forgotten"))?;
        let interrupted = dir.join("forgetting").exists();
        let mut history = History {
            index: match open_index(&dir, interrupted) {
                Ok(index) => index,
                // A damaged index holds nothing that the log does not.
                Err(_) => open_index(&dir, true)?,
            },
            dir,
            log,
            end: 0,
            entries: Vec::new(),
            by_id: HashMap::new(),
            last: HashMap::new(),
            forgotten: forgotten.into_iter().collect(),
            _lock: lock,
        };
        history.load()?;
        if history.index.stats().documents != history.by_id.len() as u64 {
            history.index = open_index(&history.dir, true)?;
            history.fill_index()?;
        }
        if interrupted {
            fs::remove_file(history.dir.join("forgetting"))?;
        }
        Ok(history)
    }

    /// Len is how many turns can be found.
    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    /// Is_empty says whether there is nothing to find.
    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    /// Has says whether a turn is here to be found.
    pub fn has(&self, id: &str) -> bool {
        self.by_id.contains_key(id)
    }

    /// Add keeps turns, in the order they were said within each session. Turns that are here
    /// already, that were forgotten or that have no text are passed over.
    pub fn add(&mut self, turns: &[Turn]) -> Result<usize, Error> {
        let mut fresh = HashSet::new();
        let turns: Vec<&Turn> = turns
            .iter()
            .filter(|turn| {
                !turn.text.trim().is_empty()
                    && !self.by_id.contains_key(&turn.id)
                    && !self.forgotten.contains(&turn.id)
                    && fresh.insert(&turn.id)
            })
            .collect();
        if turns.is_empty() {
            return Ok(0);
        }
        let mut bytes = Vec::new();
        let mut sizes = Vec::new();
        for turn in &turns {
            let start = bytes.len();
            serde_json::to_writer(&mut bytes, turn).map_err(damaged)?;
            sizes.push(bytes.len() - start);
            bytes.push(b'\n');
        }
        let written = self
            .log
            .write_all_at(&bytes, self.end)
            .and_then(|()| self.log.sync_data());
        if let Err(error) = written {
            // What was partly written must not follow the next, shorter line.
            let _ = self.log.set_len(self.end);
            return Err(error.into());
        }
        for (turn, size) in turns.iter().zip(sizes) {
            let at = self.entries.len();
            self.note(turn, size);
            self.index.add(&at.to_string(), &turn.text, turn.at_ms)?;
        }
        self.index.commit()?;
        Ok(turns.len())
    }

    /// Search gives the turns that bear most on the query, best first.
    pub fn search(&mut self, search: &Search) -> Result<Vec<Found>, Error> {
        // The index has a query language of its own, which plain words do not touch.
        let words: Vec<&str> = search
            .query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|word| !word.is_empty())
            .collect();
        let dates = Dates {
            from: search.since_ms.unwrap_or(i64::MIN),
            to: search.until_ms.unwrap_or(i64::MAX),
        };
        let mut scores = HashMap::new();
        for hit in self.index.top(&words.join(" "), CANDIDATES, dates)? {
            let at = hit.id.parse::<usize>().map_err(damaged)?;
            scores.insert(at, hit.score);
        }
        let mut candidates = Vec::new();
        for (&at, &score) in &scores {
            let entry = self.entries.get(at).ok_or_else(|| damaged("the index"))?;
            let near =
                |at: Option<usize>| at.and_then(|at| scores.get(&at)).copied().unwrap_or(0.0);
            candidates.push(rank::Candidate {
                turn: self.read(entry)?,
                words: score,
                before: near(entry.before),
                after: near(entry.after),
            });
        }
        candidates.retain(|candidate| Some(candidate.turn.session.as_str()) != search.except);
        let mut found = rank::order(search.query, candidates);
        found.truncate(search.limit);
        Ok(found)
    }

    /// Session gives the IDs of the turns of one session.
    pub fn session(&self, session: &str) -> Vec<String> {
        let mut ids = Vec::new();
        let mut next = self.last.get(session).copied();
        while let Some(at) = next {
            let entry = &self.entries[at];
            if !entry.forgotten {
                if let Ok(turn) = self.read(entry) {
                    ids.push(turn.id);
                }
            }
            next = entry.before;
        }
        ids.reverse();
        ids
    }

    /// Forget removes turns, leaving none of their words in the folder, and says how many it had.
    /// Their IDs are kept, so that they are not added again; what they were about is not.
    pub fn forget(&mut self, ids: &[String]) -> Result<usize, Error> {
        let fresh: HashSet<&String> = ids
            .iter()
            .filter(|id| !self.forgotten.contains(*id))
            .collect();
        if fresh.is_empty() {
            return Ok(0);
        }
        // While this file is there, opening the history finishes what follows.
        let marker = self.dir.join("forgetting");
        private().write(true).open(&marker)?.sync_all()?;
        File::open(&self.dir)?.sync_all()?;
        let mut list = private().append(true).open(self.dir.join("forgotten"))?;
        for id in &fresh {
            writeln!(list, "{}", serde_json::to_string(id).map_err(damaged)?)?;
        }
        list.sync_all()?;
        let mut had = 0;
        for id in fresh {
            self.forgotten.insert(id.clone());
            let Some(at) = self.by_id.remove(id) else {
                continue;
            };
            blank(&self.log, &self.entries[at])?;
            self.entries[at].forgotten = true;
            self.index.delete(&at.to_string())?;
            had += 1;
        }
        self.log.sync_data()?;
        self.index.purge()?;
        fs::remove_file(marker)?;
        Ok(had)
    }

    /// Load reads the log, drops a last line that was cut short and blanks what was forgotten.
    fn load(&mut self) -> Result<(), Error> {
        let mut reader = BufReader::new(self.log.try_clone()?);
        let mut line = Vec::new();
        loop {
            line.clear();
            reader.read_until(b'\n', &mut line)?;
            if line.pop() != Some(b'\n') {
                break;
            }
            // A line is blanked from its start, so one that begins with a space is forgotten.
            if line.is_empty() || line[0] == b' ' {
                self.push(line.len(), true);
                blank(&self.log, &self.entries[self.entries.len() - 1])?;
                continue;
            }
            let turn: Turn = serde_json::from_slice(&line).map_err(damaged)?;
            if self.forgotten.contains(&turn.id) {
                self.push(line.len(), true);
                blank(&self.log, &self.entries[self.entries.len() - 1])?;
                continue;
            }
            self.note(&turn, line.len());
        }
        self.log.set_len(self.end)?;
        self.log.sync_data()?;
        Ok(())
    }

    fn fill_index(&mut self) -> Result<(), Error> {
        for at in 0..self.entries.len() {
            if !self.entries[at].forgotten {
                let turn = self.read(&self.entries[at])?;
                self.index.add(&at.to_string(), &turn.text, turn.at_ms)?;
            }
        }
        self.index.commit()?;
        Ok(())
    }

    fn note(&mut self, turn: &Turn, bytes: usize) {
        let at = self.entries.len();
        self.push(bytes, false);
        self.by_id.insert(turn.id.clone(), at);
        if let Some(before) = self.last.insert(turn.session.clone(), at) {
            self.entries[before].after = Some(at);
            self.entries[at].before = Some(before);
        }
    }

    fn push(&mut self, bytes: usize, forgotten: bool) {
        self.entries.push(Entry {
            offset: self.end,
            bytes,
            forgotten,
            before: None,
            after: None,
        });
        self.end += bytes as u64 + 1;
    }

    fn read(&self, entry: &Entry) -> Result<Turn, Error> {
        let mut line = vec![0; entry.bytes];
        self.log.read_exact_at(&mut line, entry.offset)?;
        serde_json::from_slice(&line).map_err(damaged)
    }
}

/// Private makes files that only their owner can read.
fn private() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.create(true).truncate(false).mode(0o600);
    options
}

fn open_index(dir: &Path, afresh: bool) -> Result<LiveIndex, Error> {
    let dir = dir.join("index");
    if afresh && dir.exists() {
        fs::remove_dir_all(&dir)?;
    }
    Ok(LiveIndex::open(&dir)?)
}

/// Lines reads a file with a JSON string on each line.
fn lines(path: &Path) -> Result<Vec<String>, Error> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    text.lines()
        .map(|line| serde_json::from_str(line).map_err(damaged))
        .collect()
}

fn blank(log: &File, entry: &Entry) -> Result<(), Error> {
    Ok(log.write_all_at(&vec![b' '; entry.bytes], entry.offset)?)
}

fn damaged(reason: impl std::fmt::Display) -> Error {
    Error::Store(reason.to_string())
}
