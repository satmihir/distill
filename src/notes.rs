use crate::error::Error;
use crate::history::{Embed, History, Role, Search, Turn};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

/// Said names one turn a note rests on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Said {
    pub turn: String,
    pub session: String,
    pub at_ms: i64,
}

/// Note is one short sentence about the user, written by a model that read what was said.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Note {
    /// id is never used again for another note.
    pub id: String,
    pub topic: String,
    pub text: String,
    /// from is the turns that the words may come from, those of the notes it replaced included.
    pub from: Vec<Said>,
    /// again is the turns that said the same later, and changed no word.
    pub again: Vec<Said>,
    /// replaced_by is the note that corrected this one or took it in. It returns if that is
    /// forgotten.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) replaced_by: Option<String>,
}

impl Note {
    /// Said gives every turn the note rests on.
    pub fn said(&self) -> impl Iterator<Item = &Said> {
        self.from.iter().chain(&self.again)
    }

    /// At_ms is when the note was last said.
    pub fn at_ms(&self) -> i64 {
        self.said().map(|said| said.at_ms).max().unwrap_or(0)
    }

    pub(crate) fn is_current(&self) -> bool {
        self.replaced_by.is_none()
    }
}

/// Topic is what several notes are about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topic {
    pub name: String,
    pub notes: usize,
    /// at_ms is when the latest of its notes was last said.
    pub at_ms: i64,
}

/// Notes is what a model noted from a History, in one folder that one Notes at a time has open.
///
/// `notes.json` is the truth. `search` is made from it, a History with a turn for each note, and
/// is filled when a search has a model to embed the new ones with.
pub struct Notes {
    path: PathBuf,
    pub(crate) stored: Stored,
    search: History,
}

#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Stored {
    pub last_id: u64,
    pub notes: Vec<Note>,
    /// read has when the last turn was said that was read of each session.
    pub read: HashMap<String, i64>,
    /// unread is older turns to read again, as a note that rested on them is gone.
    pub unread: HashSet<String>,
}

impl Notes {
    /// Open opens the notes in a folder, or starts with none.
    pub fn open(dir: impl Into<PathBuf>) -> Result<Notes, Error> {
        let dir = dir.into();
        let path = dir.join("notes.json");
        let mut notes = Notes {
            search: History::open(dir.join("search"))?,
            stored: crate::file::read(&path)?.unwrap_or_default(),
            path,
        };
        notes.drop_gone()?;
        Ok(notes)
    }

    /// List gives the notes that hold, the latest first.
    pub fn list(&self) -> Vec<Note> {
        let mut notes: Vec<Note> = self.current().cloned().collect();
        notes.sort_by_key(|note| std::cmp::Reverse(note.at_ms()));
        notes
    }

    /// Topics gives what the notes are about, the latest first.
    pub fn topics(&self) -> Vec<Topic> {
        let mut topics: Vec<Topic> = Vec::new();
        for note in self.list() {
            match topics.iter_mut().find(|topic| topic.name == note.topic) {
                Some(topic) => topic.notes += 1,
                None => topics.push(Topic {
                    at_ms: note.at_ms(),
                    name: note.topic,
                    notes: 1,
                }),
            }
        }
        topics
    }

    /// Search gives the notes that bear most on a query, best first, within the search's hits and
    /// room. Its dates are those of when a note was last said, and `except` leaves out notes that
    /// rest on that session alone.
    pub fn search(&mut self, search: &Search, embed: Embed) -> Result<Vec<Note>, Error> {
        self.fill(&mut *embed)?;
        let all = Search {
            since_ms: None,
            until_ms: None,
            except: None,
            hits: usize::MAX,
            room: usize::MAX,
            ..*search
        };
        let found = self.search.search(&all, embed, None)?;
        let notes: HashMap<&str, &Note> = self.current().map(|n| (n.id.as_str(), n)).collect();
        let dates = search.since_ms.unwrap_or(i64::MIN)..=search.until_ms.unwrap_or(i64::MAX);
        let elsewhere = |note: &Note| {
            note.said()
                .any(|s| Some(s.session.as_str()) != search.except)
        };
        let mut room = search.room;
        let fits = |note: &&Note| {
            let left = room.checked_sub(note.text.chars().count().div_ceil(4));
            room = left.unwrap_or(0);
            left.is_some()
        };
        Ok(found
            .iter()
            .filter_map(|found| notes.get(found.id.as_str()).copied())
            .filter(|note| dates.contains(&note.at_ms()) && elsewhere(note))
            .take(search.hits)
            .take_while(fits)
            .cloned()
            .collect())
    }

    /// Remove deletes a note that is wrong, and those it replaced. What was said stays read, so the
    /// note does not come back by itself.
    pub fn remove(&mut self, id: &str) -> Result<(), Error> {
        if !self.current().any(|note| note.id == id) {
            return Err(Error::NotFound(id.into()));
        }
        let mut stored = self.stored.clone();
        let mut gone = vec![id.to_owned()];
        while let Some(id) = gone.pop() {
            let replaced = stored
                .notes
                .iter()
                .filter(|n| n.replaced_by.as_ref() == Some(&id));
            gone.extend(replaced.map(|note| note.id.clone()));
            stored.notes.retain(|note| note.id != id);
        }
        self.save(stored)
    }

    /// Forget removes all that came from turns the history was told to forget. Call it after each
    /// `History::forget`, and after opening, in case the last one was cut short. A note that a
    /// removed one had replaced returns, and turns left without a note are read again.
    pub fn forget(&mut self, history: &History) -> Result<(), Error> {
        let gone = |said: &Said| history.forgotten(&said.turn);
        let mut stored = self.stored.clone();
        let (removed, mut kept): (Vec<Note>, Vec<Note>) = stored
            .notes
            .into_iter()
            .partition(|note| note.from.iter().any(gone));
        for note in &mut kept {
            note.again.retain(|said| !gone(said));
            note.replaced_by
                .take_if(|by| removed.iter().any(|note| note.id == **by));
        }
        let noted: HashSet<&str> = kept
            .iter()
            .flat_map(Note::said)
            .map(|s| s.turn.as_str())
            .collect();
        let bereft = removed.iter().flat_map(Note::said);
        stored.unread.extend(
            bereft
                .filter(|said| !noted.contains(said.turn.as_str()))
                .map(|said| said.turn.clone()),
        );
        stored.unread.retain(|turn| !history.forgotten(turn));
        stored.notes = kept;
        if stored == self.stored {
            return Ok(());
        }
        self.save(stored)
    }

    pub(crate) fn current(&self) -> impl Iterator<Item = &Note> {
        self.stored.notes.iter().filter(|note| note.is_current())
    }

    pub(crate) fn save(&mut self, stored: Stored) -> Result<(), Error> {
        crate::file::write(&self.path, &stored)?;
        self.stored = stored;
        self.drop_gone()
    }

    /// Drop_gone takes out of `search` the notes that are no more. Replaced ones stay in it, as a
    /// History takes back nothing it was told to forget.
    fn drop_gone(&mut self) -> Result<(), Error> {
        let ids: HashSet<&str> = self.stored.notes.iter().map(|n| n.id.as_str()).collect();
        let had = self.search.turns().map(|turn| &turn.id);
        let gone: Vec<String> = had
            .filter(|id| !ids.contains(id.as_str()))
            .cloned()
            .collect();
        self.search.forget(&gone)?;
        Ok(())
    }

    /// Fill embeds the notes that no search has seen yet, so that the next search need not.
    pub fn fill(&mut self, embed: Embed) -> Result<(), Error> {
        let notes = self.stored.notes.iter();
        // Turns of one session help each other to be found, which notes should not.
        let turn = |n: &Note| Turn::said(&n.id, &n.id, Role::User, n.at_ms(), &n.text);
        let turns: Vec<Turn> = notes.map(turn).collect();
        self.search.store(&turns, &mut *embed)?;
        // What was kept while the caller had no model is embedded once it has one.
        let blank: Vec<Turn> = self.search.blank().into_iter().cloned().collect();
        let blank: Vec<&Turn> = blank.iter().collect();
        let anew = History::prepare(&blank, embed)?;
        if !anew.is_blank() {
            self.search.replace(anew)?;
        }
        Ok(())
    }
}
