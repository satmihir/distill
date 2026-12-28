//! Crash-recoverable persistence for turns and durable tombstones.
//!
//! The log starts with a magic and version header, followed by frames containing a marker,
//! payload length, length checksum, payload checksum and payload. Payloads contain either a
//! batch of entries or tombstone IDs. A damaged final frame can be an interrupted append, so it
//! is truncated; damage before later data is an error to avoid silently losing committed records.

mod codec;
mod frame;

use frame::{frame, header_length, later_frame, valid_frame, FRAME};

use crate::history::{Entry, Error};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

const HEADER: &[u8] = b"MEMLOG\x01\x00";

fn err(e: impl std::fmt::Display) -> Error {
    Error::Store(e.to_string())
}

/// Load live entries and durable tombstones, recovering an interrupted final write.
pub(crate) fn load(dir: &Path) -> Result<(Vec<Entry>, BTreeSet<String>), Error> {
    match fs::remove_file(dir.join("memory.tmp")) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(err(e)),
    }
    let mut file = match OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.join("memory.log"))
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok((Vec::new(), BTreeSet::new()))
        }
        Err(e) => return Err(err(e)),
    };
    let mut data = Vec::new();
    file.read_to_end(&mut data).map_err(err)?;
    if data.len() < HEADER.len() {
        if HEADER.starts_with(&data) {
            file.set_len(0).map_err(err)?;
            return Ok((Vec::new(), BTreeSet::new()));
        }
        return Err(err("invalid log header"));
    }
    if &data[..HEADER.len()] != HEADER {
        return Err(err("invalid or unsupported log header"));
    }
    let mut rows = Vec::new();
    let mut dead = BTreeSet::new();
    let mut pos = HEADER.len();
    while pos < data.len() {
        let rest = &data[pos..];
        match valid_frame(rest) {
            Some(n) => {
                codec::decode(&rest[FRAME..n], &mut rows, &mut dead)?;
                pos += n;
            }
            None => {
                if header_length(rest).is_some_and(|end| end < rest.len()) || later_frame(rest) {
                    return Err(err("corrupt record before end of log"));
                }
                file.set_len(pos as u64).map_err(err)?;
                file.sync_data().map_err(err)?;
                break;
            }
        }
    }
    Ok((rows, dead))
}

/// Append one atomic batch of entries and sync it to disk.
pub(crate) fn append(dir: &Path, new_rows: &[Entry]) -> Result<(), Error> {
    if new_rows.is_empty() {
        return Ok(());
    }
    let bytes = frame(&codec::encode_rows(new_rows));
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        // What was said is for its owner to read.
        .mode(0o600)
        .open(dir.join("memory.log"))
        .map_err(err)?;
    let old = file.metadata().map_err(err)?.len();
    file.seek(SeekFrom::End(0)).map_err(err)?;
    let result = (|| -> std::io::Result<()> {
        if old == 0 {
            file.write_all(HEADER)?;
        }
        file.write_all(&bytes)?;
        file.sync_data()?;
        if old == 0 {
            File::open(dir)?.sync_all()?;
        }
        Ok(())
    })();
    if let Err(e) = result {
        if let Err(rollback) = file.set_len(old).and_then(|_| file.sync_data()) {
            return Err(err(format!("{e}; rollback failed: {rollback}")));
        }
        return Err(err(e));
    }
    Ok(())
}

/// Atomically replace the log with the live entries and tombstones.
pub(crate) fn save(dir: &Path, rows: &[Entry], dead: &BTreeSet<String>) -> Result<(), Error> {
    let temp = dir.join("memory.tmp");
    let result = (|| -> Result<(), Error> {
        let mut file = OpenOptions::new();
        let file = file.write(true).create(true).truncate(true).mode(0o600);
        let mut file = file.open(&temp).map_err(err)?;
        file.write_all(HEADER).map_err(err)?;
        file.write_all(&frame(&codec::encode_dead(dead)))
            .map_err(err)?;
        for chunk in rows.chunks(256) {
            file.write_all(&frame(&codec::encode_rows(chunk)))
                .map_err(err)?;
        }
        file.sync_all().map_err(err)?;
        drop(file);
        fs::rename(&temp, dir.join("memory.log")).map_err(err)?;
        File::open(dir).and_then(|f| f.sync_all()).map_err(err)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Form, Part, Passage, Role, Turn};

    fn entry(id: &str, role: Role) -> Entry {
        let parts = [Form::Said, Form::Thought, Form::Call, Form::Output]
            .into_iter()
            .map(|form| Part {
                form,
                text: "é marker 🐈".into(),
            })
            .chain([Part {
                form: Form::Said,
                text: String::new(),
            }])
            .collect();
        let turn = Turn {
            id: id.into(),
            session: String::new(),
            role,
            at_ms: -99,
            parts,
        };
        let text = turn.text();
        let passages = vec![
            Passage {
                start: 0,
                end: 2,
                form: Form::Call,
                vector: vec![f32::from_bits(0x80000000), f32::from_bits(0x7fc01234)],
            },
            Passage {
                start: 0,
                end: text.len(),
                form: Form::Said,
                vector: vec![],
            },
        ];
        Entry {
            turn,
            text,
            passages,
        }
    }

    #[test]
    fn roundtrip_and_tombstones() {
        let d = tempfile::tempdir().unwrap();
        let rows: Vec<_> = [Role::User, Role::Assistant, Role::Tool, Role::System]
            .into_iter()
            .enumerate()
            .map(|(i, r)| entry(&i.to_string(), r))
            .collect();
        let dead = BTreeSet::from(["forgotten".to_string()]);
        save(d.path(), &rows[..2], &dead).unwrap();
        append(d.path(), &rows[2..]).unwrap();
        let (loaded, found) = load(d.path()).unwrap();
        assert_eq!(found, dead);
        assert_eq!(loaded.len(), 4);
        for (a, b) in loaded.iter().zip(&rows) {
            assert_eq!(a.turn, b.turn);
            assert_eq!(a.text, b.text);
            assert_eq!(a.passages.len(), 2);
            for (x, y) in a.passages.iter().zip(&b.passages) {
                assert_eq!((x.start, x.end, x.form), (y.start, y.end, y.form));
                assert_eq!(
                    x.vector.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    y.vector.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn snapshot_chunks_survive_a_torn_last_frame() {
        let d = tempfile::tempdir().unwrap();
        let rows: Vec<_> = (0..300)
            .map(|i| entry(&i.to_string(), Role::User))
            .collect();
        let dead = BTreeSet::from(["forgotten".to_string()]);
        save(d.path(), &rows, &dead).unwrap();
        assert_eq!(load(d.path()).unwrap().0.len(), 300);
        let path = d.path().join("memory.log");
        let file = OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(file.metadata().unwrap().len() - 1).unwrap();
        let (loaded, found) = load(d.path()).unwrap();
        assert_eq!(loaded.len(), 256);
        assert_eq!(found, dead);
        assert_eq!(loaded[255].turn.id, "255");
    }

    #[test]
    fn torn_tail_and_corruption() {
        let d = tempfile::tempdir().unwrap();
        append(d.path(), &[entry("a", Role::User)]).unwrap();
        let path = d.path().join("memory.log");
        let prefix = fs::read(&path).unwrap();
        append(d.path(), &[entry("b", Role::Tool)]).unwrap();
        let complete = fs::read(&path).unwrap();
        for cut in [prefix.len() + 1, prefix.len() + 20, complete.len() - 1] {
            fs::write(&path, &complete[..cut]).unwrap();
            assert_eq!(load(d.path()).unwrap().0.len(), 1);
            assert_eq!(fs::read(&path).unwrap(), prefix);
            append(d.path(), &[entry("c", Role::User)]).unwrap();
            assert_eq!(load(d.path()).unwrap().0.len(), 2);
        }
        let mut damaged = complete.clone();
        damaged[HEADER.len() + FRAME] ^= 1;
        fs::write(&path, damaged).unwrap();
        assert!(load(d.path()).is_err());
        for cut in 0..HEADER.len() {
            fs::write(&path, &HEADER[..cut]).unwrap();
            assert!(load(d.path()).unwrap().0.is_empty());
        }
    }

    #[test]
    fn save_removes_old_data_and_temp() {
        let d = tempfile::tempdir().unwrap();
        append(d.path(), &[entry("a", Role::User)]).unwrap();
        fs::write(d.path().join("memory.tmp"), b"leftover").unwrap();
        load(d.path()).unwrap();
        assert!(!d.path().join("memory.tmp").exists());
        save(d.path(), &[], &BTreeSet::from(["a".into()])).unwrap();
        for f in fs::read_dir(d.path()).unwrap() {
            assert!(!fs::read(f.unwrap().path())
                .unwrap()
                .windows("marker".len())
                .any(|w| w == b"marker"));
        }
    }
}
