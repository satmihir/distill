//! Batch access to the remaining postings of a decoded block.
use super::Cursor;

impl Cursor<'_> {
    /// Remaining documents and their frequencies, including the current one.
    /// Empty at EOF; a call to consume may invalidate these slices.
    #[inline]
    pub(in crate::index) fn block(&self) -> (&[u32], &[u32]) {
        if self.doc == u32::MAX {
            return (&[], &[]);
        }
        (
            &self.block.docs[self.block_index..self.block_count],
            &self.block.freqs[self.block_index..self.block_count],
        )
    }

    /// Advance by at most the number of entries returned by block().
    #[inline]
    pub(in crate::index) fn consume(&mut self, n: usize) {
        assert!(n <= self.block().0.len());
        if n == 0 {
            return;
        }
        self.index += n as u32;
        self.block_index += n;
        if self.index == self.df {
            self.doc = u32::MAX;
            self.freq = 0;
        } else if self.block_index == self.block_count {
            let previous = self.block.docs[self.block_count - 1];
            self.read_block(self.next_block, previous);
        } else {
            self.select();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Cursor, PostWriter};

    #[test]
    fn batches_match_individual_steps_and_seeks() {
        let dir = std::env::temp_dir().join(format!("cursor-batch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let mut w = PostWriter::create(&dir).unwrap();
        w.start();
        for i in 0..389u32 {
            let positions: Vec<_> = (0..i % 9 + 1).map(|j| j * 3 + i % 7).collect();
            w.push(i * 11, &positions).unwrap();
        }
        let df = w.end().unwrap();
        w.finish().unwrap();
        let posts = std::fs::read(dir.join("posts")).unwrap();
        let skips = std::fs::read(dir.join("skips")).unwrap();
        let make = || Cursor::new(&posts, &skips, df);
        for stride in [1, 2, 17, 31, 32, 1000] {
            let mut a = make();
            let mut b = make();
            loop {
                assert_eq!((a.doc(), a.freq()), (b.doc(), b.freq()));
                assert!(a.position_iter().eq(b.position_iter()));
                let (docs, freqs) = a.block();
                assert_eq!(docs.len(), freqs.len());
                if docs.is_empty() {
                    a.consume(0);
                    assert_eq!(a.doc(), u32::MAX);
                    break;
                }
                let n = docs.len().min(stride);
                for (&d, &f) in docs[..n].iter().zip(&freqs[..n]) {
                    assert_eq!((d, f), (b.doc(), b.freq()));
                    b.next();
                }
                a.consume(n);
            }
        }
        for target in [1, 340, 1408, 2800, u32::MAX] {
            let mut a = make();
            let mut b = make();
            a.advance(target);
            b.advance(target);
            let n = a.block().0.len();
            a.consume(n);
            for _ in 0..n {
                b.next();
            }
            assert_eq!((a.doc(), a.freq()), (b.doc(), b.freq()));
            assert!(a.position_iter().eq(b.position_iter()));
        }
        let mut empty = Cursor::new(&[], &[], 0);
        assert!(empty.block().0.is_empty());
        empty.consume(0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
