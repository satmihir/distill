//! Memory for AI assistants. Pinned memory holds the few facts worth knowing in every
//! conversation; history holds everything that was said, chats and agent work alike, and gives
//! back what bears on a question within the room the caller has; candidates are facts the user gave away in passing, with evidence that a
//! scorer weighs; and notes gather by topic what a model read in past conversations. The program using this library offers the tools, asks the language models and
//! delivers the results.

mod candidates;
mod embed;
mod error;
mod file;
mod history;
mod notes;
mod pinned;
mod reading;
mod score;

pub use candidates::{Candidate, Candidates, Effect, Event, Kind, OBSERVE};
pub use embed::Embedder;
pub use error::Error;
pub use history::{Embed, Form, Found, History, Judge, Near, Part, Prepared, Role, Search, Turn};
pub use notes::{Note, Notes, Said, Topic};
pub use pinned::{remember_schema, Fact, Pinned, Saved, Source, FACT_BYTES, REMEMBER, TOTAL_BYTES};
pub use reading::{Reading, READ};
pub use score::{Repetition, Score, Scorer, Weighted, PIN};
