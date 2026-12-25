use crate::embed::{Embedder, Vector};
use crate::error::Error;
use crate::index::{Dates, LiveIndex};
use crate::rank;
use crate::vectors::Vectors;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

/// CANDIDATES is how many turns are ranked for their words, and how many for their meaning, whatever
/// the size of the history.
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

/// Search says what to look for. Without a query and a meaning it finds nothing.
#[derive(Clone, Copy, Debug)]
pub struct Search<'a> {
    pub query: &'a str,
    /// meaning is the query's vector, to also find turns that say it in other words. It adds nothing
    /// if the turns have no vectors of its model.
    pub meaning: Option<&'a Vector>,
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
/// again whenever the two disagree. `vectors` has what an Embedder made of the turns.
pub struct History {
    dir: PathBuf,
    log: File,
    /// end is the length of the log.
    end: u64,
    /// entries has one for each line of the log. Its position is the turn's ID in the index.
    pub(crate) entries: Vec<Entry>,
    pub(crate) by_id: HashMap<String, usize>,
    /// last has the latest entry of each session.
    pub(crate) last: HashMap<String, usize>,
    pub(crate) forgotten: HashSet<String>,
    index: LiveIndex,
    pub(crate) vectors: Vectors,
    _lock: File,
}

/// Entry is where a turn's line is in the log. A forgotten turn's line is blank.
pub(crate) struct Entry {
    offset: u64,
    pub bytes: usize,
    pub at_ms: i64,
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
        let vectors = private().read(true).write(true).open(dir.join("vectors"))?;
        let forgotten = lines(&dir.join("forgotten"))?;
        let interrupted = dir.join("forgetting").exists();
        let mut history = History {
            index: match open_index(&dir, interrupted) {
                Ok(index) => index,
                // A damaged index holds nothing that the log does not.
                Err(_) => open_index(&dir, true)?,
            },
            vectors: Vectors::open(vectors)?,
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
        history.vectors.fit(history.entries.len())?;
        // A program from before there were vectors may have forgotten turns that have one.
        for (at, entry) in history.entries.iter().enumerate() {
            if entry.forgotten {
                history.vectors.blank(at)?;
            }
        }
        if interrupted {
            history.vectors.sync()?;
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

    /// Unembedded gives the latest turns that `embedder` made no vector of yet, at most `limit`.
    pub fn unembedded(&self, embedder: &Embedder, limit: usize) -> Result<Vec<Turn>, Error> {
        let known = self.vectors.of(embedder.model());
        let entries = self.entries.iter().enumerate().rev();
        entries
            .filter(|(at, entry)| !entry.forgotten && !(known && self.vectors.has(*at)))
            .take(limit)
            .map(|(_, entry)| self.read(entry))
            .collect()
    }

    /// Embed keeps the vector of a turn's text, unless the turn was forgotten in the meantime. The
    /// vectors of another model are dropped.
    pub fn embed(&mut self, id: &str, vector: &Vector) -> Result<(), Error> {
        match self.by_id.get(id) {
            Some(&at) => self.vectors.set(at, vector),
            None => Ok(()),
        }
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
        let except = search.except.map(|session| self.lines_of(session));
        let except: HashSet<usize> = except.into_iter().flatten().collect();
        let mut scores = HashMap::new();
        for hit in self.index.top(&words.join(" "), CANDIDATES, dates)? {
            let at = hit.id.parse::<usize>().map_err(damaged)?;
            if !except.contains(&at) {
                scores.insert(at, hit.score);
            }
        }
        let nearness: HashMap<usize, f32> = match search.meaning {
            Some(meaning) => (0..self.entries.len())
                .filter(|at| !except.contains(at))
                .filter(|at| (dates.from..=dates.to).contains(&self.entries[*at].at_ms))
                .filter_map(|at| Some((at, self.vectors.nearness(meaning, at)?)))
                .collect(),
            None => HashMap::new(),
        };
        let mut nearest: Vec<usize> = nearness.keys().copied().collect();
        nearest.sort_by(|a, b| nearness[b].total_cmp(&nearness[a]).then(a.cmp(b)));
        let span = nearest
            .first()
            .zip(nearest.last())
            .map(|(most, least)| (nearness[least], nearness[most]));
        nearest.truncate(CANDIDATES);
        nearest.extend(scores.keys());
        let mut candidates = Vec::new();
        for at in nearest.into_iter().collect::<HashSet<usize>>() {
            let entry = self.entries.get(at).ok_or_else(|| damaged("the index"))?;
            let near =
                |at: Option<usize>| at.and_then(|at| scores.get(&at)).copied().unwrap_or(0.0);
            candidates.push(rank::Candidate {
                turn: self.read(entry)?,
                words: near(Some(at)),
                before: near(entry.before),
                after: near(entry.after),
                nearness: nearness.get(&at).copied(),
            });
        }
        let mut found = match span {
            Some((least, most)) => rank::by_meaning(search.query, candidates, least, most),
            None => rank::by_words(search.query, candidates),
        };
        found.truncate(search.limit);
        Ok(found)
    }

    /// Session gives the IDs of the turns of one session.
    pub fn session(&self, session: &str) -> Vec<String> {
        let lines = self.lines_of(session).into_iter();
        let turns = lines.filter_map(|at| self.read(&self.entries[at]).ok());
        turns.map(|turn| turn.id).collect()
    }

    /// Lines_of gives where the turns of a session are in the log, but for forgotten ones.
    pub(crate) fn lines_of(&self, session: &str) -> Vec<usize> {
        let first = self.last.get(session).copied();
        let chain = std::iter::successors(first, |at| self.entries[*at].before);
        let mut lines: Vec<usize> = chain.filter(|at| !self.entries[*at].forgotten).collect();
        lines.reverse();
        lines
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
            self.vectors.blank(at)?;
            self.entries[at].forgotten = true;
            self.index.delete(&at.to_string())?;
            had += 1;
        }
        self.log.sync_data()?;
        self.vectors.sync()?;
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
        self.entries[at].at_ms = turn.at_ms;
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
            at_ms: 0,
            forgotten,
            before: None,
            after: None,
        });
        self.end += bytes as u64 + 1;
    }

    pub(crate) fn read(&self, entry: &Entry) -> Result<Turn, Error> {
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
