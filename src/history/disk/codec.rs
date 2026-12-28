//! Binary encoding and bounded decoding of record payloads.

use crate::history::{Entry, Error, Form, Part, Passage, Role, Turn};
use std::collections::BTreeSet;

fn number(out: &mut Vec<u8>, n: usize) {
    out.extend_from_slice(&(n as u64).to_le_bytes());
}

fn string(out: &mut Vec<u8>, s: &str) {
    number(out, s.len());
    out.extend_from_slice(s.as_bytes());
}

fn form(f: Form) -> u8 {
    match f {
        Form::Said => 0,
        Form::Thought => 1,
        Form::Call => 2,
        Form::Output => 3,
    }
}

/// Encode a batch of entries without duplicating their derived text.
pub(super) fn encode_rows(rows: &[Entry]) -> Vec<u8> {
    let mut out = vec![0];
    number(&mut out, rows.len());
    for row in rows {
        let t = &row.turn;
        string(&mut out, &t.id);
        string(&mut out, &t.session);
        out.push(match t.role {
            Role::User => 0,
            Role::Assistant => 1,
            Role::Tool => 2,
            Role::System => 3,
        });
        out.extend_from_slice(&t.at_ms.to_le_bytes());
        number(&mut out, t.parts.len());
        for p in &t.parts {
            out.push(form(p.form));
            string(&mut out, &p.text);
        }
        number(&mut out, row.passages.len());
        for p in &row.passages {
            number(&mut out, p.start);
            number(&mut out, p.end);
            out.push(form(p.form));
            number(&mut out, p.vector.len());
            for v in &p.vector {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    }
    out
}

/// Encode the durable set of forgotten IDs.
pub(super) fn encode_dead(ids: &BTreeSet<String>) -> Vec<u8> {
    let mut out = vec![1];
    number(&mut out, ids.len());
    for id in ids {
        string(&mut out, id);
    }
    out
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&v| v <= self.data.len())
            .ok_or_else(|| Error::Store("invalid record length".into()))?;
        let v = &self.data[self.pos..end];
        self.pos = end;
        Ok(v)
    }

    fn byte(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn count(&mut self, minimum: usize) -> Result<usize, Error> {
        let n = usize::try_from(self.u64()?).map_err(|_| Error::Store("count overflow".into()))?;
        if n > (self.data.len() - self.pos) / minimum {
            return Err(Error::Store("invalid count".into()));
        }
        Ok(n)
    }

    fn string(&mut self) -> Result<String, Error> {
        let n = self.count(1)?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| Error::Store("invalid UTF-8".into()))
    }

    fn form(&mut self) -> Result<Form, Error> {
        match self.byte()? {
            0 => Ok(Form::Said),
            1 => Ok(Form::Thought),
            2 => Ok(Form::Call),
            3 => Ok(Form::Output),
            _ => Err(Error::Store("invalid form".into())),
        }
    }
}

/// Decode a record payload into entries or tombstones.
pub(super) fn decode(
    data: &[u8],
    rows: &mut Vec<Entry>,
    dead: &mut BTreeSet<String>,
) -> Result<(), Error> {
    let mut r = Reader { data, pos: 0 };
    match r.byte()? {
        0 => {
            let count = r.count(34)?;
            for _ in 0..count {
                let id = r.string()?;
                let session = r.string()?;
                let role = match r.byte()? {
                    0 => Role::User,
                    1 => Role::Assistant,
                    2 => Role::Tool,
                    3 => Role::System,
                    _ => return Err(Error::Store("invalid role".into())),
                };
                let at_ms = i64::from_le_bytes(r.take(8)?.try_into().unwrap());
                let count = r.count(9)?;
                let mut parts = Vec::new();
                for _ in 0..count {
                    parts.push(Part {
                        form: r.form()?,
                        text: r.string()?,
                    });
                }
                let turn = Turn {
                    id,
                    session,
                    role,
                    at_ms,
                    parts,
                };
                let text = turn.text();
                let count = r.count(25)?;
                let mut passages = Vec::new();
                for _ in 0..count {
                    let start = usize::try_from(r.u64()?)
                        .map_err(|_| Error::Store("offset overflow".into()))?;
                    let end = usize::try_from(r.u64()?)
                        .map_err(|_| Error::Store("offset overflow".into()))?;
                    let form = r.form()?;
                    let n = r.count(4)?;
                    let mut vector = Vec::new();
                    for _ in 0..n {
                        vector.push(f32::from_bits(u32::from_le_bytes(
                            r.take(4)?.try_into().unwrap(),
                        )));
                    }
                    if start > end
                        || end > text.len()
                        || !text.is_char_boundary(start)
                        || !text.is_char_boundary(end)
                    {
                        return Err(Error::Store("invalid passage range".into()));
                    }
                    passages.push(Passage {
                        start,
                        end,
                        form,
                        vector,
                    });
                }
                rows.push(Entry {
                    turn,
                    text,
                    passages,
                });
            }
        }
        1 => {
            let count = r.count(8)?;
            for _ in 0..count {
                dead.insert(r.string()?);
            }
        }
        _ => return Err(Error::Store("invalid record type".into())),
    }
    if r.pos != data.len() {
        return Err(Error::Store("trailing record data".into()));
    }
    Ok(())
}
