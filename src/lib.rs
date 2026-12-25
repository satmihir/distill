//! Memory for AI assistants. Pinned memory holds the few facts worth knowing in every
//! conversation; history holds everything that was said, to be searched by words and, with an
//! embedder, by meaning; candidates are facts the user gave away in passing, with evidence that a
//! scorer weighs; and notes gather by topic what a model read in past conversations. The program using this library offers the tools, asks the language models and
//! delivers the results.

mod candidates;
mod embed;
mod error;
mod file;
mod history;
mod index;
mod notes;
mod pinned;
mod rank;
mod reading;
mod score;
mod vectors;

pub use candidates::{Candidate, Candidates, Effect, Event, Kind, OBSERVE};
pub use embed::{Embedder, Vector};
pub use error::Error;
pub use history::{Found, History, Role, Search, Turn};
pub use notes::{Note, Notes, Said, Topic};
pub use pinned::{remember_schema, Fact, Pinned, Saved, Source, FACT_BYTES, REMEMBER, TOTAL_BYTES};
pub use reading::{Reading, READ};
pub use score::{Repetition, Score, Scorer, Weighted, PIN};
