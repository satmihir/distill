//! Fixed-width skip entries with widths selected from collection-wide bounds.
//! A term with skips starts with one descriptor byte; terms of at most 128
//! postings have no directory bytes. Each entry is the previous
//! doc and a relative posting offset.

#[derive(Clone, Copy)]
pub(super) struct Layout {
    docs: usize,
    offsets: usize,
}

fn bytes_needed(value: u128) -> usize {
    (((128 - value.leading_zeros()) as usize + 7) / 8).clamp(1, 8)
}
impl Layout {
    pub(super) fn for_collection(docs: u32, words: u64, nonempty: u32) -> Self {
        // A term's positions occupy <=4 bytes/occurrence. Per posting at
        // most 4 header bytes plus 4 bytes each for gaps and frequencies;
        // grouped positions are selected only when they are smaller.
        let cap = 4u128 * words as u128 + 12u128 * nonempty as u128;
        Self {
            docs: bytes_needed(docs.saturating_sub(1) as u128).min(4),
            offsets: bytes_needed(cap),
        }
    }
    pub(super) fn wide() -> Self {
        Self {
            docs: 4,
            offsets: 8,
        }
    }
    pub(super) fn descriptor(self) -> u8 {
        ((self.docs - 1) | ((self.offsets - 1) << 2)) as u8
    }
    pub(super) fn from_descriptor(b: u8) -> Self {
        Self {
            docs: (b as usize & 3) + 1,
            offsets: ((b as usize >> 2) & 7) + 1,
        }
    }
    pub(super) fn size(self) -> usize {
        self.docs + self.offsets
    }
    pub(super) fn encode(self, previous: u32, offset: u64, out: &mut [u8; 12]) -> usize {
        let doc = previous.to_le_bytes();
        let off = offset.to_le_bytes();
        assert!(doc[self.docs..].iter().all(|&x| x == 0));
        assert!(off[self.offsets..].iter().all(|&x| x == 0));
        out[..self.docs].copy_from_slice(&doc[..self.docs]);
        out[self.docs..self.docs + self.offsets].copy_from_slice(&off[..self.offsets]);
        self.size()
    }
    #[inline]
    fn load(data: &[u8], n: usize) -> u64 {
        if data.len() >= 8 {
            let raw = u64::from_le_bytes(data[..8].try_into().unwrap());
            if n == 8 {
                raw
            } else {
                raw & ((1u64 << (n * 8)) - 1)
            }
        } else {
            let mut bytes = [0; 8];
            bytes[..n].copy_from_slice(&data[..n]);
            u64::from_le_bytes(bytes)
        }
    }
    #[inline]
    pub(super) fn previous(self, entry: &[u8]) -> u32 {
        Self::load(entry, self.docs) as u32
    }
    #[inline]
    pub(super) fn offset(self, entry: &[u8]) -> u64 {
        Self::load(&entry[self.docs..], self.offsets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn widths_and_high_bits_round_trip() {
        for d in 1..=4 {
            for o in 1..=8 {
                let l = Layout {
                    docs: d,
                    offsets: o,
                };
                let mut out = [0; 12];
                let doc = if d == 4 {
                    u32::MAX
                } else {
                    (1u32 << (8 * d)) - 1
                };
                let offset = if o == 8 {
                    u64::MAX
                } else {
                    (1u64 << (8 * o)) - 1
                };
                let size = l.encode(doc, offset, &mut out);
                let r = Layout::from_descriptor(l.descriptor());
                assert_eq!(r.size(), size);
                assert_eq!(r.previous(&out[..size]), doc);
                assert_eq!(r.offset(&out[..size]), offset);
            }
        }
        assert_eq!(
            Layout::for_collection(1_258_000, 332_157_942, 1_258_000).size(),
            7
        );
        assert_eq!(
            Layout::for_collection(u32::MAX, u64::MAX, u32::MAX).size(),
            12
        );
    }
}
