mod cut;
mod embed;
mod search;

/// Prepare ordered turns for semantic indexing.
pub(crate) use embed::prepare;
/// Score eligible passages against a query.
pub(crate) use search::scores;
