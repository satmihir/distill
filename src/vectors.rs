use crate::embed::Vector;
use crate::error::Error;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;

/// HEADER is how many bytes come before the rows: the model's ID and the numbers in a vector.
const HEADER: u64 = 16;

/// LARGEST is the most numbers a vector may have. A file that says more is damaged.
const LARGEST: u64 = 65_536;

/// Vectors has a row for each line of a history's log, in one file and in memory. A row of zeros
/// is a turn that has no vector, because it was not embedded yet or was forgotten.
pub(crate) struct Vectors {
    file: File,
    model: u64,
    /// size is how many numbers a vector has, 0 before there is one.
    size: usize,
    rows: Vec<f32>,
}

impl Vectors {
    /// Open reads a file of vectors, or starts with none if it is empty or damaged.
    pub fn open(file: File) -> Result<Vectors, Error> {
        let mut bytes = Vec::new();
        (&file).read_to_end(&mut bytes)?;
        let mut vectors = Vectors {
            file,
            model: 0,
            size: 0,
            rows: Vec::new(),
        };
        if let Some((header, rows)) = bytes.split_first_chunk::<{ HEADER as usize }>() {
            vectors.model = u64::from_le_bytes(header[..8].try_into().unwrap());
            let size = u64::from_le_bytes(header[8..].try_into().unwrap());
            if (1..=LARGEST).contains(&size) {
                vectors.size = size as usize;
                let numbers = rows.chunks_exact(4);
                vectors.rows = numbers
                    .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                    .collect();
            }
        }
        Ok(vectors)
    }

    /// Fit drops what is beyond a log of `lines` lines, which would be taken for the vectors of
    /// lines that are added later.
    pub fn fit(&mut self, lines: usize) -> Result<(), Error> {
        if self.size == 0 {
            return Ok(self.file.set_len(0)?);
        }
        let whole = lines.min(self.rows.len() / self.size);
        self.rows.truncate(whole * self.size);
        let end = HEADER + 4 * self.rows.len() as u64;
        Ok(self.file.set_len(end)?)
    }

    /// Get gives the vector of a line, if it has one.
    pub fn get(&self, line: usize) -> Option<Vector> {
        self.row(line).map(|row| Vector {
            model: self.model,
            values: row.to_vec(),
        })
    }

    /// Has says whether a line has a vector.
    pub fn has(&self, line: usize) -> bool {
        self.row(line).is_some()
    }

    /// Of says whether these are vectors of a model.
    pub fn of(&self, model: u64) -> bool {
        self.size > 0 && self.model == model
    }

    /// Set keeps the vector of a line. Vectors of another model are dropped first.
    pub fn set(&mut self, line: usize, vector: &Vector) -> Result<(), Error> {
        if !self.of(vector.model) {
            self.file.set_len(0)?;
            self.rows.clear();
            self.model = vector.model;
            self.size = vector.values.len();
            let mut header = self.model.to_le_bytes().to_vec();
            header.extend((self.size as u64).to_le_bytes());
            self.file.write_all_at(&header, 0)?;
        }
        self.write(line, &vector.values)
    }

    /// Blank overwrites the vector of a line, if it has one, as a vector tells what was said.
    pub fn blank(&mut self, line: usize) -> Result<(), Error> {
        if !self.has(line) {
            return Ok(());
        }
        self.write(line, &vec![0.0; self.size])
    }

    /// Sync makes sure that what was written is on the disk.
    pub fn sync(&self) -> Result<(), Error> {
        Ok(self.file.sync_data()?)
    }

    /// Nearness is the cosine between a vector and that of a line, if it has one.
    pub fn nearness(&self, vector: &Vector, line: usize) -> Option<f32> {
        let row = self.row(line).filter(|_| self.of(vector.model))?;
        // Sums side by side are what a compiler turns into vector instructions.
        let mut sums = [0.0f32; 16];
        for (a, b) in row.chunks(16).zip(vector.values.chunks(16)) {
            for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
                *sum += a * b;
            }
        }
        Some(sums.iter().sum())
    }

    fn row(&self, line: usize) -> Option<&[f32]> {
        let row = self.rows.get(line * self.size..(line + 1) * self.size)?;
        row.iter().any(|x| *x != 0.0).then_some(row)
    }

    fn write(&mut self, line: usize, values: &[f32]) -> Result<(), Error> {
        let start = line * self.size;
        let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.file.write_all_at(&bytes, HEADER + 4 * start as u64)?;
        if self.rows.len() < start + self.size {
            self.rows.resize(start + self.size, 0.0);
        }
        self.rows[start..start + self.size].copy_from_slice(values);
        Ok(())
    }
}
