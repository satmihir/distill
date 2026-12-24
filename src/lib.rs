//! Memory for AI assistants. Pinned memory holds the few facts worth knowing in every
//! conversation; the program using this library offers the tool and delivers the facts.

mod pinned;

pub use pinned::{
    remember_schema, Error, Fact, Pinned, Saved, Source, FACT_BYTES, REMEMBER, TOTAL_BYTES,
};
