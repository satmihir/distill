//! Block-coded posting lists. A block has at most 32 postings. Its header gives
//! bit widths of document gaps, frequencies and position deltas. A two-byte
//! header encodes three five-bit widths; its count is the lesser of 32 and
//! the remaining term frequency. A flagged four-byte header gives an explicit
//! count and widths for early-shortened blocks and widths of 32. Gaps and
//! frequencies are stored minus one. An extended header can mark position
//! payloads split into four groups of eight postings, each with its own width.
//! A huge singleton may instead use position flag 0x40, a u32 byte length,
//! and byte-aligned 128-gap chunks with a width byte per chunk. Arrays are
//! bit-packed separately, so a cursor can skip positions without decoding.
//!
//! Blocks end at every 128th posting, and may end sooner to bound the writer's
//! position buffer. A fixed-width skip entry at each 128-posting boundary gives
//! its previous document and byte offset relative to the term,
//! plus an upward-quantized saturation bound for the preceding 128 postings.
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[path = "skip.rs"]
mod skip;
use skip::Layout;

#[path = "block_kernel.rs"]
mod block_kernel;

const GROUP: usize = 32;
const SKIP_BLOCK: u32 = 128;
const POSITION_BUFFER: usize = 64 * 1024;
// Extended position flag for a singleton posting with independently packed
// groups of position gaps. It is distinct from the four-document-group flag.
const CHUNKED_POSITIONS: u8 = 0x40;
const POSITION_CHUNK: usize = 128;

fn width(values: &[u64]) -> u8 {
    (64 - values.iter().copied().max().unwrap_or(0).leading_zeros()) as u8
}
fn pack(values: &[u64], width: u8, out: &mut Vec<u8>) {
    let mut bits = 0u64;
    let mut used = 0u32;
    for &v in values {
        bits |= v << used;
        used += width as u32;
        while used >= 8 {
            out.push(bits as u8);
            bits >>= 8;
            used -= 8;
        }
    }
    if used > 0 {
        out.push(bits as u8);
    }
}
fn unpack_small<const W: usize>(data: &[u8], at: &mut usize, count: usize, out: &mut [u64; GROUP]) {
    let mut i = 0;
    while i + 8 <= count && *at + 8 <= data.len() {
        let bits = u64::from_le_bytes(data[*at..*at + 8].try_into().unwrap());
        const {
            assert!(W > 0 && W <= 8);
        }
        let mask = (1u64 << W) - 1;
        for j in 0..8 {
            out[i + j] = (bits >> (j * W)) & mask;
        }
        i += 8;
        *at += W;
    }
    if i < count {
        let mut bits = 0u64;
        let mut used = 0usize;
        let mask = (1u64 << W) - 1;
        for slot in &mut out[i..count] {
            while used < W {
                bits |= (data[*at] as u64) << used;
                *at += 1;
                used += 8;
            }
            *slot = bits & mask;
            bits >>= W;
            used -= W;
        }
    }
}
fn unpack(data: &[u8], at: &mut usize, width: u8, count: usize, out: &mut [u64; GROUP]) {
    match width {
        1 => return unpack_small::<1>(data, at, count, out),
        2 => return unpack_small::<2>(data, at, count, out),
        3 => return unpack_small::<3>(data, at, count, out),
        4 => return unpack_small::<4>(data, at, count, out),
        5 => return unpack_small::<5>(data, at, count, out),
        6 => return unpack_small::<6>(data, at, count, out),
        7 => return unpack_small::<7>(data, at, count, out),
        8 => return unpack_small::<8>(data, at, count, out),
        _ => (),
    }
    let mut bits = 0u64;
    let mut used = 0u32;
    let mask = if width == 0 { 0 } else { (1u64 << width) - 1 };
    for slot in &mut out[..count] {
        while used < width as u32 {
            bits |= (data[*at] as u64) << used;
            *at += 1;
            used += 8;
        }
        *slot = bits & mask;
        bits >>= width;
        used -= width as u32;
    }
}

pub(in crate::index) struct PostWriter {
    posts: BufWriter<File>,
    skips: BufWriter<File>,
    post_offset: u64,
    skip_offset: u64,
    term_offset: u64,
    df: u32,
    previous: u32,
    words: u64,
    nonempty: u32,
    layout: Layout,
    gaps: Vec<u64>,
    freqs: Vec<u64>,
    positions: Vec<u64>,
    position_width: u8,
}
impl PostWriter {
    pub(in crate::index) fn create(dir: &Path) -> crate::index::Result<Self> {
        Ok(Self {
            posts: BufWriter::new(File::create(dir.join("posts"))?),
            skips: BufWriter::new(File::create(dir.join("skips"))?),
            post_offset: 0,
            skip_offset: 0,
            term_offset: 0,
            df: 0,
            previous: u32::MAX,
            words: 0,
            nonempty: 0,
            layout: Layout::wide(),
            gaps: Vec::with_capacity(GROUP),
            freqs: Vec::with_capacity(GROUP),
            positions: Vec::new(),
            position_width: 0,
        })
    }
    pub(in crate::index) fn set_collection(&mut self, words: u64, nonempty: u32) {
        self.words = words;
        self.nonempty = nonempty;
    }
    pub(in crate::index) fn set_document_count(&mut self, docs: u32) {
        self.layout = Layout::for_collection(docs, self.words, self.nonempty);
    }
    pub(in crate::index) fn start(&mut self) -> (u64, u64) {
        debug_assert!(self.gaps.is_empty());
        self.term_offset = self.post_offset;
        self.df = 0;
        self.previous = u32::MAX;
        (self.post_offset, self.skip_offset)
    }
    fn write_header(&mut self, final_block: bool, grouped: bool) -> crate::index::Result<()> {
        let mut b = Vec::with_capacity(400);
        let (g, f, p) = (width(&self.gaps), width(&self.freqs), self.position_width);
        if !grouped && (final_block || self.gaps.len() == GROUP) && g < 32 && f < 32 && p < 32 {
            let header = g as u16 | ((f as u16) << 5) | ((p as u16) << 10);
            b.extend_from_slice(&header.to_le_bytes());
        } else {
            // The flag is the high bit of the second byte in little endian.
            b.extend_from_slice(&[
                self.gaps.len() as u8,
                g | 0x80,
                f,
                p | if grouped { 0x80 } else { 0 },
            ]);
        }
        pack(&self.gaps, g, &mut b);
        pack(&self.freqs, f, &mut b);
        self.posts.write_all(&b)?;
        self.post_offset += b.len() as u64;
        self.gaps.clear();
        self.freqs.clear();
        Ok(())
    }
    fn flush_block(&mut self, final_block: bool) -> crate::index::Result<()> {
        if self.gaps.is_empty() {
            return Ok(());
        }
        // Four independently packed groups of eight documents isolate position
        // outliers while retaining constant-time addressing for phrase queries.
        let mut widths = [0u8; 4];
        let mut ends = [0usize; 4];
        let mut start = 0usize;
        let mut grouped_size = 8usize;
        for (i, chunk) in self.freqs.chunks(8).enumerate() {
            let end = start + chunk.iter().map(|v| *v as usize + 1).sum::<usize>();
            widths[i] = width(&self.positions[start..end]);
            ends[i] = end;
            grouped_size += ((end - start) * widths[i] as usize + 7) / 8;
            start = end;
        }
        let plain_size = (self.positions.len() * self.position_width as usize + 7) / 8;
        // Extended headers cost two extra bytes when a compact header is possible.
        let grouped = grouped_size + 2 < plain_size;
        self.write_header(final_block, grouped)?;
        let mut packed = Vec::with_capacity(plain_size);
        if grouped {
            packed.extend_from_slice(&((grouped_size - 8) as u32).to_le_bytes());
            packed.extend_from_slice(&widths);
            let mut start = 0;
            for i in 0..4 {
                if ends[i] == 0 {
                    break;
                }
                pack(&self.positions[start..ends[i]], widths[i], &mut packed);
                start = ends[i];
            }
        } else {
            pack(&self.positions, self.position_width, &mut packed);
        }
        self.posts.write_all(&packed)?;
        self.post_offset += packed.len() as u64;
        self.positions.clear();
        self.position_width = 0;
        Ok(())
    }
    pub(in crate::index) fn push(
        &mut self,
        doc: u32,
        positions: &[u32],
    ) -> crate::index::Result<()> {
        assert!(!positions.is_empty() && positions.len() <= u32::MAX as usize);
        assert!(self.df == 0 || doc > self.previous);
        let mut pos_width = 0u8;
        let mut prev = 0u32;
        for (i, &p) in positions.iter().enumerate() {
            assert!(i == 0 || p > prev);
            let delta = if i == 0 { p } else { p - prev };
            pos_width = pos_width.max((32 - delta.leading_zeros()) as u8);
            prev = p;
        }
        if self.gaps.len() == GROUP
            || self.positions.len() + positions.len() > POSITION_BUFFER / 8
            || (self.df > 0 && self.df % SKIP_BLOCK == 0)
        {
            self.flush_block(false)?;
        }
        if self.df > 0 && self.df % SKIP_BLOCK == 0 {
            if self.df == SKIP_BLOCK {
                self.skips.write_all(&[self.layout.descriptor()])?;
                self.skip_offset += 1;
            }
            let mut encoded = [0u8; 12];
            let len = self.layout.encode(
                self.previous,
                self.post_offset - self.term_offset,
                &mut encoded,
            );
            self.skips.write_all(&encoded[..len])?;
            self.skip_offset += len as u64;
        }
        let freq = positions.len() as u32;
        self.gaps.push((doc.wrapping_sub(self.previous) - 1) as u64);
        self.freqs.push((freq - 1) as u64);
        self.position_width = self.position_width.max(pos_width);
        self.df += 1;
        self.previous = doc;
        if positions.len() > POSITION_BUFFER / 8 {
            // Choose by exact size. Only a small chunk is buffered; the input
            // slice is traversed twice, once to size and once to write.
            let plain_width = self.position_width;
            let plain_size = (positions.len() * plain_width as usize + 7) / 8;
            let mut chunk_size = 0usize;
            let mut previous = 0u32;
            for chunk in positions.chunks(POSITION_CHUNK) {
                let mut w = 0u32;
                for &p in chunk {
                    w = w.max(32 - (p - previous).leading_zeros());
                    previous = p;
                }
                chunk_size += 1 + (chunk.len() * w as usize + 7) / 8;
            }
            let chunked = chunk_size + 4 < plain_size && chunk_size <= u32::MAX as usize;
            if chunked {
                self.position_width = CHUNKED_POSITIONS;
            }
            self.write_header(false, false)?;
            if chunked {
                self.posts.write_all(&(chunk_size as u32).to_le_bytes())?;
                self.post_offset += 4;
                let mut deltas = [0u64; POSITION_CHUNK];
                let mut buffer = Vec::with_capacity(1 + POSITION_CHUNK * 4);
                previous = 0;
                for chunk in positions.chunks(POSITION_CHUNK) {
                    for (slot, &p) in deltas.iter_mut().zip(chunk) {
                        *slot = (p - previous) as u64;
                        previous = p;
                    }
                    let w = width(&deltas[..chunk.len()]);
                    buffer.clear();
                    buffer.push(w);
                    pack(&deltas[..chunk.len()], w, &mut buffer);
                    self.posts.write_all(&buffer)?;
                    self.post_offset += buffer.len() as u64;
                }
            } else {
                let mut bits = 0u128;
                let mut used = 0u32;
                let mut buffer = Vec::with_capacity(8192);
                prev = 0;
                for (i, &p) in positions.iter().enumerate() {
                    let delta = if i == 0 { p } else { p - prev };
                    prev = p;
                    bits |= (delta as u128) << used;
                    used += plain_width as u32;
                    while used >= 8 {
                        buffer.push(bits as u8);
                        bits >>= 8;
                        used -= 8;
                    }
                    if buffer.len() >= 8192 {
                        self.posts.write_all(&buffer)?;
                        self.post_offset += buffer.len() as u64;
                        buffer.clear();
                    }
                }
                if used > 0 {
                    buffer.push(bits as u8);
                }
                self.posts.write_all(&buffer)?;
                self.post_offset += buffer.len() as u64;
            }
            self.position_width = 0;
        } else {
            prev = 0;
            for (i, &p) in positions.iter().enumerate() {
                self.positions
                    .push(if i == 0 { p as u64 } else { (p - prev) as u64 });
                prev = p;
            }
        }
        Ok(())
    }
    pub(in crate::index) fn end(&mut self) -> crate::index::Result<u32> {
        self.flush_block(true)?;
        Ok(self.df)
    }
    pub(in crate::index) fn finish(mut self) -> crate::index::Result<()> {
        self.posts.flush()?;
        self.skips.flush()?;
        Ok(())
    }
}

#[path = "cursor_batch.rs"]
mod cursor_batch;

struct DecodedBlock {
    // Prefix occurrence counts fit in u32: regular blocks have at most 8192
    // positions and a larger posting occupies its own block.
    docs: [u32; GROUP],
    freqs: [u32; GROUP],
    positions: [u32; GROUP],
}

pub(in crate::index) struct Cursor<'a> {
    posts: &'a [u8],
    skips: &'a [u8],
    df: u32,
    skip_layout: Layout,
    index: u32,
    doc: u32,
    freq: u32,
    positions_base: usize,
    position_width: u8,
    block_count: usize,
    block_index: usize,
    next_block: usize,
    block: Box<DecodedBlock>,
}
impl<'a> Cursor<'a> {
    pub(in crate::index) fn new(posts: &'a [u8], skips: &'a [u8], df: u32) -> Self {
        let (layout, skips) = if df > SKIP_BLOCK {
            (Layout::from_descriptor(skips[0]), &skips[1..])
        } else {
            (Layout::wide(), skips)
        };
        let mut c = Self {
            posts,
            skips,
            df,
            skip_layout: layout,
            index: 0,
            doc: u32::MAX,
            freq: 0,
            positions_base: 0,
            position_width: 0,
            block_count: 0,
            block_index: 0,
            next_block: 0,
            block: Box::new(DecodedBlock {
                docs: [0; GROUP],
                freqs: [0; GROUP],
                positions: [0; GROUP],
            }),
        };
        if df > 0 {
            c.read_block(0, u32::MAX);
        }
        c
    }
    fn read_block(&mut self, offset: usize, previous: u32) {
        let header = u16::from_le_bytes([self.posts[offset], self.posts[offset + 1]]);
        let (count, g, f, p, mut at) = if header & 0x8000 == 0 {
            (
                (self.df - self.index).min(GROUP as u32) as usize,
                (header & 31) as u8,
                ((header >> 5) & 31) as u8,
                ((header >> 10) & 31) as u8,
                offset + 2,
            )
        } else {
            (
                self.posts[offset] as usize,
                self.posts[offset + 1] & 0x7f,
                self.posts[offset + 2],
                self.posts[offset + 3],
                offset + 4,
            )
        };
        assert!(count > 0 && count <= GROUP);
        #[cfg(target_arch = "x86_64")]
        let use_fused =
            count == GROUP && g <= 16 && f <= 16 && std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_fused = false;
        let occurrences;
        if use_fused {
            #[cfg(target_arch = "x86_64")]
            {
                occurrences = block_kernel::fused(
                    &self.posts[at..],
                    g,
                    f,
                    previous,
                    &mut self.block.docs,
                    &mut self.block.freqs,
                    &mut self.block.positions,
                );
                at += 4 * (g as usize + f as usize);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!();
            }
        } else {
            let mut gaps = [0; GROUP];
            let mut freqs = [0; GROUP];
            unpack(self.posts, &mut at, g, count, &mut gaps);
            unpack(self.posts, &mut at, f, count, &mut freqs);
            #[cfg(target_arch = "x86_64")]
            let full = count == GROUP;
            #[cfg(not(target_arch = "x86_64"))]
            let full = false;
            if full {
                #[cfg(target_arch = "x86_64")]
                {
                    occurrences = block_kernel::decode(
                        &gaps,
                        &freqs,
                        previous,
                        &mut self.block.docs,
                        &mut self.block.freqs,
                        &mut self.block.positions,
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    unreachable!();
                }
            } else {
                let mut doc = previous;
                let mut total = 0u32;
                for i in 0..count {
                    doc = doc.wrapping_add(gaps[i] as u32 + 1);
                    self.block.docs[i] = doc;
                    self.block.freqs[i] = freqs[i] as u32 + 1;
                    self.block.positions[i] = total;
                    total += self.block.freqs[i];
                }
                occurrences = total;
            }
        }
        self.position_width = p;
        if p & 0x80 != 0 {
            let bytes = u32::from_le_bytes(self.posts[at..at + 4].try_into().unwrap()) as usize;
            self.positions_base = at + 4;
            self.next_block = at + 8 + bytes;
        } else if p == CHUNKED_POSITIONS {
            let bytes = u32::from_le_bytes(self.posts[at..at + 4].try_into().unwrap()) as usize;
            self.positions_base = at + 4;
            self.next_block = at + 4 + bytes;
        } else {
            self.positions_base = at * 8;
            self.next_block = (self.positions_base + occurrences as usize * p as usize + 7) / 8;
        }
        self.block_count = count;
        self.block_index = 0;
        self.select();
    }
    fn select(&mut self) {
        let i = self.block_index;
        self.doc = self.block.docs[i];
        self.freq = self.block.freqs[i];
    }
    pub(in crate::index) fn doc(&self) -> u32 {
        self.doc
    }
    pub(in crate::index) fn freq(&self) -> u32 {
        self.freq
    }
    pub(in crate::index) fn next(&mut self) {
        if self.doc == u32::MAX {
            return;
        }
        self.index += 1;
        if self.index == self.df {
            self.doc = u32::MAX;
            self.freq = 0;
            return;
        }
        self.block_index += 1;
        if self.block_index == self.block_count {
            self.read_block(self.next_block, self.doc);
        } else {
            self.select();
        }
    }
    pub(in crate::index) fn advance(&mut self, target: u32) {
        if self.doc >= target {
            return;
        }
        if self.block_index + 1 < self.block_count
            && self.block.docs[self.block_index + 1] >= target
        {
            self.block_index += 1;
            self.index += 1;
            self.select();
            return;
        }
        // Most forward seeks still land in the already decoded block. Avoid
        // touching the 128-posting directory for those targets.
        if target <= self.block.docs[self.block_count - 1] {
            // The next posting was too small, and the block's last is large
            // enough, so at least two postings remain. Most such seeks land
            // within four; handle those with two independent comparisons.
            let start = self.block_index;
            let end = self.block_count;
            let nearby = (start + 4).min(end - 1);
            let offset = if self.block.docs[nearby] >= target {
                2 + usize::from(self.block.docs[start + 2] < target)
                    + usize::from(start + 3 < end && self.block.docs[start + 3] < target)
            } else {
                nearby - start
                    + 1
                    + self.block.docs[nearby + 1..end].partition_point(|&doc| doc < target)
            };
            self.block_index += offset;
            self.index += offset as u32;
            self.select();
            return;
        }
        let next_skip = (self.index / SKIP_BLOCK + 1) as usize;
        let count = self.df.saturating_sub(1) as usize / SKIP_BLOCK as usize;
        // Avoid directory binary search when the target lies before the next
        // skip boundary; this is the common case for nearby advances.
        if next_skip <= count {
            let at = (next_skip - 1) * self.skip_layout.size();
            let previous = self.skip_layout.previous(&self.skips[at..]);
            if previous < target {
                // Most crossings reach the next skip; bracket farther seeks
                // exponentially before searching the small remaining range.
                let mut lo = next_skip;
                let mut step = 1usize;
                let mut hi;
                loop {
                    hi = (next_skip - 1 + step).min(count);
                    if hi == count {
                        break;
                    }
                    let at = hi * self.skip_layout.size();
                    let d = self.skip_layout.previous(&self.skips[at..]);
                    if d >= target {
                        break;
                    }
                    lo = hi + 1;
                    step = step.saturating_mul(2);
                }
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    let at = mid * self.skip_layout.size();
                    let d = self.skip_layout.previous(&self.skips[at..]);
                    if d < target {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let at = (lo - 1) * self.skip_layout.size();
                let prev = self.skip_layout.previous(&self.skips[at..]);
                let offset = self.skip_layout.offset(&self.skips[at..]) as usize;
                self.index = lo as u32 * SKIP_BLOCK;
                self.read_block(offset, prev);
            }
        }
        while self.block.docs[self.block_count - 1] < target {
            let remaining = self.block_count - self.block_index;
            if self.index as u64 + remaining as u64 >= self.df as u64 {
                self.index = self.df;
                self.doc = u32::MAX;
                self.freq = 0;
                return;
            }
            self.index += remaining as u32;
            self.read_block(self.next_block, self.block.docs[self.block_count - 1]);
        }
        let start = self.block_index;
        let offset = self.block.docs[start..self.block_count].partition_point(|&doc| doc < target);
        self.block_index += offset;
        self.index += offset as u32;
        self.select();
    }
    /// Iterate the current document's positions without allocating.
    pub(in crate::index) fn position_iter(&self) -> impl Iterator<Item = u32> + '_ {
        let chunked = self.position_width == CHUNKED_POSITIONS;
        let (mut width, mut at) = if chunked {
            (0, self.positions_base * 8)
        } else if self.position_width & 0x80 != 0 {
            let group = self.block_index / 8;
            let widths = &self.posts[self.positions_base..self.positions_base + 4];
            let width = widths[group] as usize;
            let mut base = self.positions_base + 4;
            for i in 0..group {
                let n = self.block.positions[(i + 1) * 8] - self.block.positions[i * 8];
                base += (n as usize * widths[i] as usize + 7) / 8;
            }
            (
                width,
                base * 8
                    + (self.block.positions[self.block_index] - self.block.positions[group * 8])
                        as usize
                        * width,
            )
        } else {
            let width = self.position_width as usize;
            (
                width,
                self.positions_base + self.block.positions[self.block_index] as usize * width,
            )
        };
        let mut pos = 0u32;
        let mut remaining = self.freq;
        let mut mask = if width == 0 { 0 } else { (1u64 << width) - 1 };
        let mut chunk_remaining = 0usize;
        std::iter::from_fn(move || {
            if remaining == 0 {
                return None;
            }
            if chunked && chunk_remaining == 0 {
                // Every chunk starts on a byte boundary and has its own width.
                at = (at + 7) & !7;
                width = self.posts[at / 8] as usize;
                at += 8;
                mask = if width == 0 { 0 } else { (1u64 << width) - 1 };
                chunk_remaining = POSITION_CHUNK.min(remaining as usize);
            }
            if chunked {
                chunk_remaining -= 1;
            }
            let mut n = 0u64;
            let shift = at % 8;
            let byte = at / 8;
            let bytes = (shift + width + 7) / 8;
            for j in 0..bytes {
                n |= (self.posts[byte + j] as u64) << (j * 8);
            }
            pos += ((n >> shift) & mask) as u32;
            at += width;
            remaining -= 1;
            Some(pos)
        })
    }
    pub(in crate::index) fn positions(&self, out: &mut Vec<u32>) {
        out.clear();
        out.extend(self.position_iter());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    #[test]
    fn all_unpack_widths_and_short_tails() {
        let mut state = 0x3198_ae13_45ed_298fu64;
        for width in 0..=32u8 {
            for count in 1..=GROUP {
                let mask = (1u64 << width) - 1;
                let mut input = [0u64; GROUP];
                for x in &mut input[..count] {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *x = (state >> 20) & mask;
                }
                let mut encoded = Vec::new();
                pack(&input[..count], width, &mut encoded);
                let encoded_len = encoded.len();
                for padding in [0, 8] {
                    let mut bytes = encoded.clone();
                    bytes.resize(encoded_len + padding, 0x9d);
                    let mut at = 0;
                    let mut decoded = [u64::MAX; GROUP];
                    unpack(&bytes, &mut at, width, count, &mut decoded);
                    assert_eq!(
                        &decoded[..count],
                        &input[..count],
                        "width={width} count={count} padding={padding}"
                    );
                    assert_eq!(at, encoded_len);
                }
            }
        }
    }
    #[test]
    fn compact_headers_tails_and_wide_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "post-header-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut w = PostWriter::create(&dir).unwrap();
        let mut cases = Vec::new();
        for count in 1..=65u32 {
            let offsets = w.start();
            for i in 0..count {
                w.push(i * 3, &[i]).unwrap();
            }
            let df = w.end().unwrap();
            cases.push((offsets, df));
        }
        let wide = w.start();
        w.push(u32::MAX - 1, &[0, u32::MAX]).unwrap();
        let df = w.end().unwrap();
        w.finish().unwrap();
        let p = std::fs::read(dir.join("posts")).unwrap();
        let s = std::fs::read(dir.join("skips")).unwrap();
        for ((po, so), df) in cases {
            let mut c = Cursor::new(&p[po as usize..], &s[so as usize..], df);
            assert_eq!(p[po as usize + 1] & 0x80, 0);
            for i in 0..df {
                assert_eq!(c.doc(), i * 3);
                assert_eq!(c.position_iter().collect::<Vec<_>>(), vec![i]);
                c.next();
            }
            assert_eq!(c.doc(), u32::MAX);
        }
        assert_ne!(p[wide.0 as usize + 1] & 0x80, 0);
        let mut c = Cursor::new(&p[wide.0 as usize..], &s[wide.1 as usize..], df);
        assert_eq!(c.doc(), u32::MAX - 1);
        assert_eq!(c.position_iter().collect::<Vec<_>>(), vec![0, u32::MAX]);
        c.next();
        assert_eq!(c.doc(), u32::MAX);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn compressed_skip_boundaries_and_random_seeks() {
        let dir = std::env::temp_dir().join(format!(
            "post-compact-skips-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut w = PostWriter::create(&dir).unwrap();
        w.set_collection(5_000, 800);
        w.set_document_count(u32::MAX);
        let (po, so) = w.start();
        let mut docs = Vec::new();
        let mut state = 42u32;
        let mut doc = 0x8000_0000u32;
        for _ in 0..700 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            doc += 1 + (state % 100);
            docs.push(doc);
            w.push(doc, &[0]).unwrap();
        }
        let df = w.end().unwrap();
        w.finish().unwrap();
        let p = std::fs::read(dir.join("posts")).unwrap();
        let s = std::fs::read(dir.join("skips")).unwrap();
        let posts = &p[po as usize..];
        let skips = &s[so as usize..];
        let mut targets = Vec::new();
        for i in 1..6 {
            let prev = docs[i * 128 - 1];
            let next = docs[i * 128];
            targets.extend([prev, prev + 1, next - 1, next, next + 1]);
        }
        for _ in 0..4000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            targets.push(docs[0] + state % (docs.last().unwrap() - docs[0] + 50));
        }
        for target in targets {
            let mut c = Cursor::new(posts, skips, df);
            c.advance(target);
            let expected = docs
                .iter()
                .copied()
                .find(|&d| d >= target)
                .unwrap_or(u32::MAX);
            assert_eq!(c.doc(), expected, "target {target}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn grouped_positions_widths_tails_and_seeks() {
        let dir = std::env::temp_dir().join(format!(
            "post-groups-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut w = PostWriter::create(&dir).unwrap();
        let mut cases = Vec::new();
        for count in 9..=32u32 {
            for bits in 8..=32u32 {
                let offsets = w.start();
                let mut expected = Vec::new();
                for i in 0..count {
                    let positions = if i < 8 {
                        vec![1u32 << (bits - 1), (1u32 << (bits - 1)) + 1]
                    } else {
                        vec![i % 3, i % 3 + 1, i % 3 + 2]
                    };
                    w.push(i * 2, &positions).unwrap();
                    expected.push(positions);
                }
                let df = w.end().unwrap();
                cases.push((offsets, df, expected));
            }
        }
        w.finish().unwrap();
        let p = std::fs::read(dir.join("posts")).unwrap();
        let s = std::fs::read(dir.join("skips")).unwrap();
        let mut grouped = 0;
        for ((po, so), df, expected) in cases {
            if p[po as usize + 1] & 128 != 0 && p[po as usize + 3] & 128 != 0 {
                grouped += 1;
            }
            let mut c = Cursor::new(&p[po as usize..], &s[so as usize..], df);
            for i in 0..df as usize {
                assert_eq!(c.doc(), i as u32 * 2);
                assert!(c.position_iter().eq(expected[i].iter().copied()));
                c.next();
            }
            for i in (0..df as usize).rev() {
                let mut c = Cursor::new(&p[po as usize..], &s[so as usize..], df);
                c.advance(i as u32 * 2);
                assert!(c.position_iter().eq(expected[i].iter().copied()));
            }
        }
        assert!(grouped > 100);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn position_iterator_after_skips() {
        let dir = std::env::temp_dir().join(format!(
            "post-iter-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut writer = PostWriter::create(&dir).unwrap();
        writer.start();
        let dense: Vec<u32> = (0..100_000).map(|i| i * 3).collect();
        for i in 0..260 {
            let single = [i * 1000];
            writer
                .push(i * 2, if i == 256 { &dense } else { &single })
                .unwrap();
        }
        let df = writer.end().unwrap();
        writer.finish().unwrap();
        let posts = std::fs::read(dir.join("posts")).unwrap();
        let skips = std::fs::read(dir.join("skips")).unwrap();
        let mut c = Cursor::new(&posts, &skips, df);
        assert_eq!(c.position_iter().collect::<Vec<_>>(), [0]);
        c.advance(512);
        assert_eq!(c.doc(), 512);
        assert!(c.position_iter().eq(dense.iter().copied()));
        assert_eq!(c.position_iter().take(3).collect::<Vec<_>>(), [0, 3, 6]);
        let mut out = vec![42];
        c.positions(&mut out);
        assert_eq!(out, dense);
        c.next();
        assert_eq!(c.position_iter().collect::<Vec<_>>(), [257_000]);
        c.advance(u32::MAX);
        assert_eq!(c.position_iter().next(), None);
        c.positions(&mut out);
        assert!(out.is_empty());
        let empty = Cursor::new(&[], &[], 0);
        assert_eq!(empty.position_iter().next(), None);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn chunked_giant_positions_seek() {
        let dir = std::env::temp_dir().join(format!(
            "post-chunk-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut giant: Vec<u32> = (0..9000).collect();
        giant.extend([u32::MAX - 1, u32::MAX]);
        let uniform: Vec<u32> = (0..9002).collect();
        let mut w = PostWriter::create(&dir).unwrap();
        let (p, s) = w.start();
        for i in 0..300u32 {
            let single = [i];
            let positions: &[u32] = if [63, 127, 128, 255].contains(&i) {
                &giant
            } else if i == 256 {
                &uniform
            } else {
                &single
            };
            w.push(i * 2, positions).unwrap();
        }
        let df = w.end().unwrap();
        w.finish().unwrap();
        let posts = std::fs::read(dir.join("posts")).unwrap();
        let skips = std::fs::read(dir.join("skips")).unwrap();
        for i in [63, 127, 128, 255, 256] {
            let mut c = Cursor::new(&posts[p as usize..], &skips[s as usize..], df);
            c.advance(i * 2);
            let expected = if i == 256 { &uniform } else { &giant };
            assert_eq!(c.position_width == CHUNKED_POSITIONS, i != 256);
            assert!(c.position_iter().eq(expected.iter().copied()));
            let mut out = vec![42];
            c.positions(&mut out);
            assert_eq!(&out, expected);
            if i != 256 {
                let overlaps = c
                    .position_iter()
                    .zip(c.position_iter().skip(1))
                    .filter(|(a, b)| a.checked_add(1) == Some(*b))
                    .count();
                assert_eq!(overlaps, 9000);
            }
            c.next();
            let next = if i == 127 {
                &giant[..]
            } else if i == 255 {
                &uniform[..]
            } else {
                &[]
            };
            if next.is_empty() {
                assert_eq!(c.position_iter().collect::<Vec<_>>(), [i + 1]);
            } else {
                assert!(c.position_iter().eq(next.iter().copied()));
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn giant_and_extreme_positions() {
        let dir = std::env::temp_dir().join(format!(
            "post-big-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut w = PostWriter::create(&dir).unwrap();
        let (p, s) = w.start();
        let giant: Vec<u32> = (0..100_000).map(|i| i * 2).collect();
        for i in 0..300u32 {
            if i == 63 || i == 127 || i == 128 || i == 255 {
                w.push(i * 100_000, &giant).unwrap();
            } else if i == 299 {
                w.push(i * 100_000, &[0, u32::MAX]).unwrap();
            } else {
                w.push(i * 100_000, &[0]).unwrap();
            }
        }
        let df = w.end().unwrap();
        w.finish().unwrap();
        let posts = std::fs::read(dir.join("posts")).unwrap();
        let skips = std::fs::read(dir.join("skips")).unwrap();
        let mut c = Cursor::new(&posts[p as usize..], &skips[s as usize..], df);
        let mut positions = Vec::new();
        for i in 0..300u32 {
            assert_eq!(c.doc(), i * 100_000);
            c.positions(&mut positions);
            assert!(c.position_iter().eq(positions.iter().copied()));
            if i == 63 || i == 127 || i == 128 || i == 255 {
                assert_eq!(positions, giant);
            } else if i == 299 {
                assert_eq!(positions, vec![0, u32::MAX]);
            } else {
                assert_eq!(positions, vec![0]);
            }
            c.next();
        }
        assert_eq!(c.position_iter().next(), None);
        for i in [63, 127, 128, 129, 255, 256, 299] {
            let mut c = Cursor::new(&posts[p as usize..], &skips[s as usize..], df);
            c.advance(i * 100_000);
            assert_eq!(c.doc(), i * 100_000);
            c.positions(&mut positions);
            assert!(c.position_iter().eq(positions.iter().copied()));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn seek_skip_boundaries_random_and_high_docs() {
        let dir = std::env::temp_dir().join(format!(
            "post-seeks-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut w = PostWriter::create(&dir).unwrap();
        w.set_collection(100_000, 10_000);
        let (p, s) = w.start();
        let docs: Vec<u32> = (0..4097u32).map(|i| 0x8000_0000 + i * 8191).collect();
        for (i, &doc) in docs.iter().enumerate() {
            let positions: Vec<u32> = (0..(i % 4 + 1) as u32)
                .map(|j| j * 3 + i as u32 % 17)
                .collect();
            w.push(doc, &positions).unwrap();
        }
        let df = w.end().unwrap();
        w.finish().unwrap();
        let posts = std::fs::read(dir.join("posts")).unwrap();
        let skips = std::fs::read(dir.join("skips")).unwrap();
        let make = || Cursor::new(&posts[p as usize..], &skips[s as usize..], df);
        let check = |c: &Cursor<'_>, expected: usize| {
            assert_eq!(c.doc(), docs.get(expected).copied().unwrap_or(u32::MAX));
            if expected < docs.len() {
                assert_eq!(c.freq(), (expected % 4 + 1) as u32);
                assert!(c
                    .position_iter()
                    .eq((0..(expected % 4 + 1) as u32).map(|j| j * 3 + expected as u32 % 17)));
            }
        };
        for i in (0..docs.len()).step_by(128) {
            for t in [
                docs[i].saturating_sub(1),
                docs[i],
                docs[i].saturating_add(1),
            ] {
                let mut c = make();
                c.advance(t);
                check(&c, docs.partition_point(|&d| d < t));
            }
        }
        let mut seed = 0x48e2_912a_8a91_b19du64;
        for _ in 0..200 {
            let mut c = make();
            let mut expected = 0usize;
            for _ in 0..80 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let distance = ((seed >> 16) % 600_000) as u32;
                let t = c.doc().saturating_add(distance);
                c.advance(t);
                expected += docs[expected..].partition_point(|&d| d < t);
                check(&c, expected);
                if expected == docs.len() {
                    break;
                }
            }
            c.advance(u32::MAX);
            check(&c, docs.len());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn round_trip_and_skips() {
        let dir = std::env::temp_dir().join(format!(
            "post-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut writer = PostWriter::create(&dir).unwrap();
        let mut terms = Vec::new();
        for &count in &[0u32, 1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1025] {
            let offsets = writer.start();
            for i in 0..count {
                let positions: Vec<_> = (0..(i % 5 + 1)).map(|j| j * 131 + i % 17).collect();
                writer.push(i * 1009, &positions).unwrap();
            }
            let df = writer.end().unwrap();
            terms.push((offsets, df));
        }
        writer.finish().unwrap();
        let posts = std::fs::read(dir.join("posts")).unwrap();
        let skips = std::fs::read(dir.join("skips")).unwrap();
        for ((p, s), count) in terms {
            let make = || Cursor::new(&posts[p as usize..], &skips[s as usize..], count);
            let mut c = make();
            for i in (0..count).step_by(7) {
                c.advance(i * 1009);
                assert_eq!(c.doc(), i * 1009);
                assert_eq!(c.freq(), i % 5 + 1);
                assert!(c
                    .position_iter()
                    .eq((0..(i % 5 + 1)).map(|j| j * 131 + i % 17)));
            }
            c.advance(u32::MAX);
            assert_eq!(c.doc(), u32::MAX);
            let mut c = make();
            for i in 0..count {
                assert_eq!(c.doc(), i * 1009);
                assert_eq!(c.freq(), i % 5 + 1);
                let mut positions = vec![999];
                c.positions(&mut positions);
                assert_eq!(
                    positions,
                    (0..(i % 5 + 1))
                        .map(|j| j * 131 + i % 17)
                        .collect::<Vec<_>>()
                );
                c.next();
            }
            assert_eq!(c.doc(), u32::MAX);
            for i in 0..=count {
                let mut c = make();
                c.advance(i * 1009);
                assert_eq!(c.doc(), if i == count { u32::MAX } else { i * 1009 });
                if i < count {
                    let expected = (0..(i % 5 + 1))
                        .map(|j| j * 131 + i % 17)
                        .collect::<Vec<_>>();
                    assert!(c.position_iter().eq(expected.iter().copied()));
                }
                if i > 0 {
                    let mut c = make();
                    c.advance((i - 1) * 1009 + 1);
                    assert_eq!(c.doc(), if i == count { u32::MAX } else { i * 1009 });
                }
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
