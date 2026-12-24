//! Intern a parsed query without losing repeated-clause or repeated-word weights.
use super::Sign;
use std::collections::HashMap;

pub(super) struct Clause {
    pub sign: Sign,
    pub words: Vec<usize>,
}
pub(super) struct Query {
    pub words: Vec<String>,
    pub positive: Vec<bool>,
    pub clauses: Vec<Clause>,
}
impl Query {
    pub fn compile(clauses: Vec<super::Clause>) -> Self {
        let mut query = Self {
            words: Vec::new(),
            positive: Vec::new(),
            clauses: Vec::new(),
        };
        let mut intern = HashMap::new();
        for clause in clauses {
            let mut words = Vec::with_capacity(clause.words.len());
            for stem in clause.words {
                let next = query.words.len();
                let id = *intern.entry(stem.clone()).or_insert_with(|| {
                    query.words.push(stem);
                    query.positive.push(false);
                    next
                });
                if clause.sign != Sign::Excluded {
                    query.positive[id] = true;
                }
                words.push(id);
            }
            query.clauses.push(Clause {
                sign: clause.sign,
                words,
            });
        }
        query
    }
    pub fn has_positive(&self) -> bool {
        self.clauses.iter().any(|c| c.sign != Sign::Excluded)
    }
}
