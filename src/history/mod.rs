//! Everything that was said, kept in one folder, and a search that gives back what is worth
//! reading: turns ranked by meaning and by words, then shown whole or as excerpts within the room
//! the caller has.

mod dense;
mod disk;
mod pack;
mod rank;
mod reader;
mod words;

pub(crate) use crate::error::Error;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{DirBuilder, File, OpenOptions};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::PathBuf;
pub(crate) use words::stem;

/// Role is who a turn is from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// A person speaking to the assistant.
    User,
    /// The assistant's own message.
    Assistant,
    /// A response from a tool.
    Tool,
    /// A system message.
    System,
}

/// Form is what a part of a turn is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Form {
    /// Said is what a person, the assistant or the system wrote for the other to read.
    Said,
    /// Thought is the assistant's reasoning before it answered.
    Thought,
    /// Call is a tool that the assistant called: its name and its arguments.
    Call,
    /// Output is what a tool gave back.
    Output,
}

/// Part is a stretch of a turn, and what it is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Part {
    pub form: Form,
    pub text: String,
}

/// Turn is one message of a session.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Turn {
    /// id is the caller's own, and names no other turn of any session.
    pub id: String,
    pub session: String,
    pub role: Role,
    /// at_ms is when it was said, in milliseconds since 1970.
    pub at_ms: i64,
    /// parts are in the order they were written. A chat message has one, of form Said.
    pub parts: Vec<Part>,
}

impl Turn {
    /// Said makes a turn of plain words, as a chat message is.
    pub fn said(id: &str, session: &str, role: Role, at_ms: i64, text: &str) -> Turn {
        Turn {
            id: id.into(),
            session: session.into(),
            role,
            at_ms,
            parts: vec![Part {
                form: Form::Said,
                text: text.into(),
            }],
        }
    }

    /// Text is the whole turn as it is read: its parts in order, with a newline between two.
    pub fn text(&self) -> String {
        let texts: Vec<&str> = self.parts.iter().map(|part| part.text.as_str()).collect();
        texts.join("\n")
    }
}

/// Search says what to look for and how much may come back.
#[derive(Clone, Copy, Debug)]
pub struct Search<'a> {
    /// query is a question or the words to look for.
    pub query: &'a str,
    /// since_ms and until_ms bound when a turn was said, both ends included.
    pub since_ms: Option<i64>,
    pub until_ms: Option<i64>,
    /// except leaves one session out, such as the one that is asking.
    pub except: Option<&'a str>,
    /// hits is the most turns to give.
    pub hits: usize,
    /// room is the most text to give in all, in tokens. A text takes a quarter of its characters,
    /// rounded up.
    pub room: usize,
}

/// Found is one hit: a turn, and the text of it to read, which is the turn's whole text or one
/// unbroken piece of it. A search gives no turn twice, as a hit or near one. Scores compare only
/// within one search.
#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    pub id: String,
    pub session: String,
    pub role: Role,
    pub at_ms: i64,
    pub text: String,
    pub score: f32,
    /// near is, for a hit in agent work, the turns that frame it, in the order they were said: the
    /// prompt that opened its exchange, the assistant's last spoken answer in it, and the next
    /// prompt. They take of the search's room and not of its hits.
    pub near: Vec<Near>,
}

/// Near is a turn of a hit's session to read with it, shown whole or as one unbroken piece.
#[derive(Clone, Debug, PartialEq)]
pub struct Near {
    pub id: String,
    pub role: Role,
    pub at_ms: i64,
    pub text: String,
}

/// Embed gives a vector for each text, all of one length, from the caller's embedding model, which
/// reads about the first 2,000 characters of a text. `Embedder::vectors` is one. A caller without
/// a model gives empty vectors: searches then go by words alone, and `History::blank` lists what
/// to embed once there is a model.
pub type Embed<'a> = &'a mut dyn FnMut(&[&str]) -> Vec<Vec<f32>>;

/// Judge gives, for a query and texts, how well each text answers the query, higher for better,
/// from the caller's reading model. Not every caller has one.
pub type Judge<'a> = &'a mut dyn FnMut(&str, &[&str]) -> Vec<f32>;

/// Prepared is turns cut into passages and embedded, ready for `History::keep`.
pub struct Prepared(Vec<Entry>);

impl Prepared {
    /// Is_blank says whether none of it has a vector, as from a caller without a model.
    pub(crate) fn is_blank(&self) -> bool {
        let vectors = self.0.iter().flat_map(|entry| &entry.passages);
        vectors.into_iter().all(|passage| passage.vector.is_empty())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Entry {
    pub(crate) turn: Turn,
    pub(crate) text: String,
    pub(crate) passages: Vec<Passage>,
}

#[derive(Clone, Debug)]
pub(crate) struct Passage {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) form: Form,
    pub(crate) vector: Vec<f32>,
}

/// Scored is a turn's best passage for a query, and how well it does.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scored {
    pub(crate) row: usize,
    pub(crate) passage: usize,
    pub(crate) score: f32,
}

/// History is everything that was said, in one folder that one History at a time has open.
///
/// `memory.log` holds the turns with their vectors and the IDs of forgotten ones. All of it is
/// read into memory when the folder is opened.
pub struct History {
    dir: PathBuf,
    rows: Vec<Entry>,
    dead: BTreeSet<String>,
    /// index is made at the first search and dropped when turns are forgotten.
    index: Option<words::Index>,
    _lock: File,
}

impl History {
    /// Open opens the history in a folder, making an empty one if there is none.
    pub fn open(dir: impl Into<PathBuf>) -> Result<History, Error> {
        let dir = dir.into();
        DirBuilder::new().recursive(true).mode(0o700).create(&dir)?;
        let mut lock = OpenOptions::new();
        let lock = lock.create(true).truncate(false).write(true).mode(0o600);
        let lock = lock.open(dir.join("lock"))?;
        lock.try_lock()
            .map_err(|_| Error::Store(format!("{} is open elsewhere", dir.display())))?;
        let (rows, dead) = disk::load(&dir)?;
        Ok(History {
            dir,
            rows,
            dead,
            index: None,
            _lock: lock,
        })
    }

    /// Len is how many turns can be found.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Is_empty says whether there is nothing to find.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Has says whether a turn is here to be found.
    pub fn has(&self, id: &str) -> bool {
        self.rows.iter().any(|row| row.turn.id == id)
    }

    /// Session gives the IDs of the turns of one session.
    pub fn session(&self, session: &str) -> Vec<String> {
        let rows = self.rows.iter().filter(|row| row.turn.session == session);
        rows.map(|row| row.turn.id.clone()).collect()
    }

    /// Missing gives the turns that are neither here nor forgotten, which `prepare` and `keep`
    /// would add.
    pub fn missing<'a>(&self, turns: &'a [Turn]) -> Vec<&'a Turn> {
        let mut ids = self.known();
        turns.iter().filter(|turn| ids.insert(&turn.id)).collect()
    }

    /// Prepare cuts turns into passages and embeds them, which takes the time. It needs no History,
    /// so a program can let searches go on meanwhile.
    pub fn prepare(turns: &[&Turn], embed: Embed) -> Result<Prepared, Error> {
        Ok(Prepared(dense::prepare(turns, embed)?))
    }

    /// Keep adds prepared turns, in the order they were said, and says how many were new. A turn
    /// whose ID is here already, or was forgotten, is passed over.
    pub fn keep(&mut self, prepared: Prepared) -> Result<usize, Error> {
        let entries: Vec<Entry> = {
            // Two of one ID in what was prepared: the first stays.
            let mut ids: HashSet<String> = self.known().into_iter().map(str::to_owned).collect();
            let fresh = prepared.0.into_iter();
            fresh
                .filter(|entry| ids.insert(entry.turn.id.clone()))
                .collect()
        };
        if entries.is_empty() {
            return Ok(0);
        }
        disk::append(&self.dir, &entries)?;
        if let Some(index) = &mut self.index {
            index.extend(&entries);
        }
        let count = entries.len();
        self.rows.extend(entries);
        Ok(count)
    }

    /// Blank gives the turns that were kept with empty vectors, by a caller that had no model.
    pub fn blank(&self) -> Vec<&Turn> {
        let blank = |row: &&Entry| row.passages.iter().any(|passage| passage.vector.is_empty());
        let rows = self.rows.iter().filter(blank);
        rows.map(|row| &row.turn).collect()
    }

    /// Replace swaps in turns that were prepared anew, such as with another embedding model, for
    /// those of the same IDs, and says how many it swapped.
    pub fn replace(&mut self, prepared: Prepared) -> Result<usize, Error> {
        let mut anew: HashMap<String, Entry> = prepared
            .0
            .into_iter()
            .map(|entry| (entry.turn.id.clone(), entry))
            .collect();
        let before = anew.len();
        let rows = self.rows.iter();
        let rows: Vec<Entry> = rows
            .map(|row| anew.remove(&row.turn.id).unwrap_or_else(|| row.clone()))
            .collect();
        disk::save(&self.dir, &rows, &self.dead)?;
        self.rows = rows;
        self.index = None;
        Ok(before - anew.len())
    }

    /// Store prepares and keeps turns in one call.
    pub fn store(&mut self, turns: &[Turn], embed: Embed) -> Result<usize, Error> {
        let new = self.missing(turns);
        if new.is_empty() {
            return Ok(0);
        }
        let prepared = History::prepare(&new, embed)?;
        self.keep(prepared)
    }

    /// Search gives what bears most on the query, best first, within the search's hits and room.
    pub fn search(
        &mut self,
        search: &Search,
        embed: Embed,
        judge: Option<Judge>,
    ) -> Result<Vec<Found>, Error> {
        if search.hits == 0 || search.room == 0 || self.rows.is_empty() {
            return Ok(Vec::new());
        }
        let eligible: Vec<bool> = self
            .rows
            .iter()
            .map(|row| {
                search.since_ms.is_none_or(|since| row.turn.at_ms >= since)
                    && search.until_ms.is_none_or(|until| row.turn.at_ms <= until)
                    && search.except != Some(row.turn.session.as_str())
            })
            .collect();
        if !eligible.contains(&true) {
            return Ok(Vec::new());
        }
        let semantic = dense::scores(&self.rows, &eligible, search.query, embed)?;
        let lexical = self
            .index
            .get_or_insert_with(|| words::Index::build(&self.rows))
            .scores(search.query);
        let mut ranked = rank::order(&self.rows, search, &eligible, &semantic, &lexical);
        if let Some(judge) = judge {
            reader::rerank(&self.rows, search, &mut ranked, judge)?;
        }
        Ok(pack::show(&self.rows, search, &ranked))
    }

    /// Mentioning gives only the turns that have a word of the query, those with most of them
    /// first: what somebody looking for a thing to forget expects. It asks no model.
    pub fn mentioning(&mut self, search: &Search) -> Vec<Found> {
        let index = self
            .index
            .get_or_insert_with(|| words::Index::build(&self.rows));
        let mut scores = index.scores(search.query).into_iter();
        let mut ranked: Vec<Scored> = Vec::new();
        for (row, entry) in self.rows.iter().enumerate() {
            let passages = scores.by_ref().take(entry.passages.len()).enumerate();
            let best = passages.max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
            if let Some((passage, score)) = best.filter(|(_, score)| *score > 0.0) {
                ranked.push(Scored {
                    row,
                    passage,
                    score,
                });
            }
        }
        // Of equal matches, the latest.
        let at_ms = |scored: &Scored| self.rows[scored.row].turn.at_ms;
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(at_ms(b).cmp(&at_ms(a))));
        pack::show(&self.rows, search, &ranked)
    }

    /// Forget removes turns, leaving none of their words in the folder, and says how many it had.
    /// Their IDs are kept, so that they are not added again; what they were about is not.
    pub fn forget(&mut self, ids: &[String]) -> Result<usize, Error> {
        let mut dead = self.dead.clone();
        dead.extend(ids.iter().cloned());
        if dead.len() == self.dead.len() {
            return Ok(0);
        }
        let rows = self.rows.iter();
        let rows: Vec<Entry> = rows
            .filter(|row| !dead.contains(&row.turn.id))
            .cloned()
            .collect();
        let had = self.rows.len() - rows.len();
        disk::save(&self.dir, &rows, &dead)?;
        self.rows = rows;
        self.dead = dead;
        self.index = None;
        Ok(had)
    }

    /// Forgotten says whether a turn was told to be forgotten.
    pub(crate) fn forgotten(&self, id: &str) -> bool {
        self.dead.contains(id)
    }

    /// Turns gives the turns that can be found, in the order they were kept.
    pub(crate) fn turns(&self) -> impl Iterator<Item = &Turn> {
        self.rows.iter().map(|row| &row.turn)
    }

    fn known(&self) -> HashSet<&str> {
        let here = self.rows.iter().map(|row| row.turn.id.as_str());
        here.chain(self.dead.iter().map(String::as_str)).collect()
    }
}
