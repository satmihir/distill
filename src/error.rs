use crate::pinned::TOTAL_BYTES;
use std::fmt;

/// Error says why a call changed nothing, in words a model or a person can act on.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// Store is a file this library did not write.
    Store(String),
    /// NotFound carries the ID that names no fact or note.
    NotFound(String),
    /// Full carries how many bytes the facts would have taken.
    Full(usize),
    /// Refused says what is wrong with the text.
    Refused(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(error) => write!(f, "memory: {error}"),
            Error::Store(reason) => write!(f, "memory cannot be read: {reason}"),
            Error::NotFound(id) => write!(f, "nothing in memory has the ID {id}"),
            Error::Full(bytes) => write!(
                f,
                "pinned memory is full: this would take {bytes} of {TOTAL_BYTES} bytes. Replace a \
                 fact that matters less, or leave this one out."
            ),
            Error::Refused(reason) => f.write_str(reason),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Error::Io(error)
    }
}

impl From<crate::index::Error> for Error {
    fn from(error: crate::index::Error) -> Self {
        match error {
            crate::index::Error::Io(error) => Error::Io(error),
            other => Error::Store(other.to_string()),
        }
    }
}
