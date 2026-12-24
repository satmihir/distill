//! Exact live queries over immutable segments and mutable postings.
//! Only current-query iterator state and a bounded result heap are retained.
mod eval;
mod parse;
mod posting;
mod union;

use crate::index::View;
use crate::index::{Dates, Error, Found, Result};

#[derive(Default)]
pub(in crate::index) struct Queries;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sign {
    Required,
    Optional,
    Excluded,
}
struct Clause {
    sign: Sign,
    words: Vec<String>,
}

fn parse(query: &str) -> Result<Vec<Clause>> {
    let mut out = Vec::new();
    let mut rest = query;
    loop {
        rest = rest.trim_start_matches(char::is_whitespace);
        if rest.is_empty() {
            break;
        }
        let sign = match rest.as_bytes()[0] {
            b'+' => {
                rest = &rest[1..];
                Sign::Required
            }
            b'-' => {
                rest = &rest[1..];
                Sign::Excluded
            }
            _ => Sign::Optional,
        };
        let part;
        if let Some(tail) = rest.strip_prefix('"') {
            let Some(end) = tail.find('"') else {
                return Err(Error::Query("unclosed quote".into()));
            };
            part = &tail[..end];
            rest = &tail[end + 1..];
            if rest.chars().next().is_some_and(|c| !c.is_whitespace()) {
                return Err(Error::Query("characters after quote".into()));
            }
        } else {
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            part = &rest[..end];
            if part.contains('"') {
                return Err(Error::Query("quote in clause".into()));
            }
            rest = &rest[end..];
        }
        let mut words = Vec::new();
        crate::index::text::words(part, |word| words.push(crate::index::stem(word)));
        if !words.is_empty() {
            out.push(Clause { sign, words });
        }
    }
    Ok(out)
}

impl Queries {
    pub(in crate::index) fn top(
        &mut self,
        view: View<'_>,
        query: &str,
        k: usize,
        dates: Dates,
    ) -> Result<Vec<Found>> {
        let clauses = parse(query)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        eval::top(view, &parse::Query::compile(clauses), k, dates)
    }
}

#[cfg(test)]
impl Queries {
    fn count(&mut self, view: View<'_>, query: &str, dates: Dates) -> Result<u64> {
        Ok(self.top(view, query, usize::MAX, dates)?.len() as u64)
    }
}

#[cfg(test)]
mod tests;
