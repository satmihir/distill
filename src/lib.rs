//! Memory for AI assistants. Pinned memory holds the few facts worth knowing in every
//! conversation; history holds everything that was said, to be searched by words and, with an
//! embedder, by meaning; candidates are facts the user gave away in passing, with evidence that a
//! scorer weighs. The program using this library offers the tools, asks the language models and
//! delivers the results.

mod candidates;
mod embed;
mod error;
mod file;
mod history;
mod index;
mod pinned;
mod rank;
mod score;
mod vectors;

pub use candidates::{Candidate, Candidates, Effect, Event, Kind, OBSERVE};
pub use embed::{Embedder, Vector};
pub use error::Error;
pub use history::{Found, History, Role, Search, Turn};
pub use pinned::{remember_schema, Fact, Pinned, Saved, Source, FACT_BYTES, REMEMBER, TOTAL_BYTES};
pub use score::{Repetition, Score, Scorer, Weighted, PIN};
