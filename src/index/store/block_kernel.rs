//! Prefix-sum stage for complete posting blocks. SSE2 is mandatory on x86-64;
//! other architectures retain the scalar decoder. The input arrays are fully
//! initialized and 32 elements long, so each 16-byte load remains in-bounds.
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn decode(
    gaps: &[u64; 32],
    freqs: &[u64; 32],
    previous: u32,
    docs: &mut [u32; 32],
    out_freqs: &mut [u32; 32],
    positions: &mut [u32; 32],
) -> u32 {
    // SAFETY: SSE2 is part of the x86-64 baseline. Arrays contain 32 elements;
    // every load and store accesses exactly four consecutive elements.
    unsafe { decode_sse2(gaps, freqs, previous, docs, out_freqs, positions) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn decode_sse2(
    gaps: &[u64; 32],
    freqs: &[u64; 32],
    previous: u32,
    docs: &mut [u32; 32],
    out_freqs: &mut [u32; 32],
    positions: &mut [u32; 32],
) -> u32 {
    let mut doc = previous;
    let mut total = 0u32;
    let one = _mm_set1_epi32(1);
    for i in (0..32).step_by(4) {
        // The low halves of the packed u64s are the original u32 values.
        let to_u32 = |array: &[u64; 32]| {
            let lo = _mm_loadu_si128(array.as_ptr().add(i).cast());
            let hi = _mm_loadu_si128(array.as_ptr().add(i + 2).cast());
            _mm_unpacklo_epi64(_mm_shuffle_epi32::<0x88>(lo), _mm_shuffle_epi32::<0x88>(hi))
        };
        let delta = _mm_add_epi32(to_u32(gaps), one);
        let frequency = _mm_add_epi32(to_u32(freqs), one);
        let prefix = |v: __m128i| {
            let a = _mm_add_epi32(v, _mm_slli_si128::<4>(v));
            _mm_add_epi32(a, _mm_slli_si128::<8>(a))
        };
        let d = _mm_add_epi32(prefix(delta), _mm_set1_epi32(doc as i32));
        let inclusive = prefix(frequency);
        let positions_v = _mm_add_epi32(
            _mm_sub_epi32(inclusive, frequency),
            _mm_set1_epi32(total as i32),
        );
        _mm_storeu_si128(docs.as_mut_ptr().add(i).cast(), d);
        _mm_storeu_si128(out_freqs.as_mut_ptr().add(i).cast(), frequency);
        _mm_storeu_si128(positions.as_mut_ptr().add(i).cast(), positions_v);
        doc = _mm_cvtsi128_si32(_mm_srli_si128::<12>(d)) as u32;
        total = total.wrapping_add(_mm_cvtsi128_si32(_mm_srli_si128::<12>(inclusive)) as u32);
    }
    total
}

// Byte-shuffle masks gather up to three bytes straddling each bit field
// into its own u32 lane. Each 128-bit half sees the same broadcast input
// but uses different field indices.
#[cfg(target_arch = "x86_64")]
const fn shuffle_masks() -> [[u8; 32]; 17] {
    let mut out = [[0x80; 32]; 17];
    let mut w = 1;
    while w <= 16 {
        let mut i = 0;
        while i < 8 {
            let byte = i * w / 8;
            out[w][i * 4] = byte as u8;
            if byte + 1 < 16 {
                out[w][i * 4 + 1] = (byte + 1) as u8;
            }
            if byte + 2 < 16 {
                out[w][i * 4 + 2] = (byte + 2) as u8;
            }
            i += 1;
        }
        w += 1;
    }
    out
}
#[cfg(target_arch = "x86_64")]
const fn shift_masks() -> [[u32; 8]; 17] {
    let mut out = [[0; 8]; 17];
    let mut w = 1;
    while w <= 16 {
        let mut i = 0;
        while i < 8 {
            out[w][i] = ((i * w) % 8) as u32;
            i += 1;
        }
        w += 1;
    }
    out
}
#[cfg(target_arch = "x86_64")]
static SHUFFLES: [[u8; 32]; 17] = shuffle_masks();
#[cfg(target_arch = "x86_64")]
static SHIFTS: [[u32; 8]; 17] = shift_masks();

/// Decode two full 32-value streams, and compute both prefix sums. `data`
/// starts at the first gap and contains at least 4*(g+f) bytes.
#[cfg(target_arch = "x86_64")]
pub(super) fn fused(
    data: &[u8],
    g: u8,
    f: u8,
    previous: u32,
    docs: &mut [u32; 32],
    freqs: &mut [u32; 32],
    positions: &mut [u32; 32],
) -> u32 {
    assert!(g <= 16 && f <= 16 && data.len() >= 4 * (g as usize + f as usize));
    assert!(std::is_x86_feature_detected!("avx2"));
    unsafe {
        fused_avx2(
            data, g as usize, f as usize, previous, docs, freqs, positions,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fused_avx2(
    data: &[u8],
    g: usize,
    f: usize,
    previous: u32,
    docs: &mut [u32; 32],
    freqs: &mut [u32; 32],
    positions: &mut [u32; 32],
) -> u32 {
    // Each read is in bounds, or a zero-padded copy of exactly w bytes.
    // The caller validates all 4*(g+f) encoded bytes.
    let unpack8 = |offset: usize, w: usize| -> __m256i {
        if w == 0 {
            return _mm256_setzero_si256();
        }
        let bytes = if w <= 8 {
            let raw = if data.len() - offset >= 8 {
                u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
            } else {
                let mut tmp = [0u8; 8];
                tmp[..w].copy_from_slice(&data[offset..offset + w]);
                u64::from_le_bytes(tmp)
            };
            _mm256_set1_epi64x(raw as i64)
        } else {
            // Eight fields occupy exactly w bytes. The final group can end at
            // the file boundary, so pad a local copy when a full load won't fit.
            let input = if data.len() - offset >= 16 {
                _mm_loadu_si128(data.as_ptr().add(offset).cast())
            } else {
                let mut tmp = [0u8; 16];
                tmp[..w].copy_from_slice(&data[offset..offset + w]);
                _mm_loadu_si128(tmp.as_ptr().cast())
            };
            _mm256_broadcastsi128_si256(input)
        };
        let masks = _mm256_loadu_si256(SHUFFLES[w].as_ptr().cast());
        let shifts = _mm256_loadu_si256(SHIFTS[w].as_ptr().cast());
        let unpacked = _mm256_srlv_epi32(_mm256_shuffle_epi8(bytes, masks), shifts);
        _mm256_and_si256(unpacked, _mm256_set1_epi32(((1u32 << w) - 1) as i32))
    };
    let prefix = |v: __m256i| {
        let a = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
        let b = _mm256_add_epi32(a, _mm256_slli_si256::<8>(a));
        let lower = _mm256_castsi256_si128(b);
        let sum = _mm_shuffle_epi32::<0xff>(lower);
        _mm256_add_epi32(b, _mm256_inserti128_si256::<1>(_mm256_setzero_si256(), sum))
    };
    let one = _mm256_set1_epi32(1);
    let mut doc = previous;
    let mut total = 0u32;
    for k in 0..4 {
        let tf = _mm256_add_epi32(unpack8(4 * g + k * f, f), one);
        // A zero gap width represents consecutive document IDs. Avoid the
        // unpack and prefix dependency chain for this common case.
        let d = if g == 0 {
            _mm256_add_epi32(
                _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8),
                _mm256_set1_epi32(doc as i32),
            )
        } else {
            let deltas = _mm256_add_epi32(unpack8(k * g, g), one);
            _mm256_add_epi32(prefix(deltas), _mm256_set1_epi32(doc as i32))
        };
        let inclusive = prefix(tf);
        let pos = _mm256_add_epi32(
            _mm256_sub_epi32(inclusive, tf),
            _mm256_set1_epi32(total as i32),
        );
        _mm256_storeu_si256(docs.as_mut_ptr().add(k * 8).cast(), d);
        _mm256_storeu_si256(freqs.as_mut_ptr().add(k * 8).cast(), tf);
        _mm256_storeu_si256(positions.as_mut_ptr().add(k * 8).cast(), pos);
        doc = if g == 0 {
            doc.wrapping_add(8)
        } else {
            _mm_extract_epi32::<3>(_mm256_extracti128_si256::<1>(d)) as u32
        };
        total = total
            .wrapping_add(_mm_extract_epi32::<3>(_mm256_extracti128_si256::<1>(inclusive)) as u32);
    }
    total
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    #[test]
    fn fused_matches_scalar_exact_end_and_padding() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x42ea2912_u64;
        for g in 0..=16u8 {
            for f in 0..=16u8 {
                for _ in 0..100 {
                    let mut gaps = [0u64; 32];
                    let mut frequencies = [0u64; 32];
                    for i in 0..32 {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        gaps[i] = seed & ((1u64 << g) - 1);
                        frequencies[i] = (seed >> 24) & ((1u64 << f) - 1);
                    }
                    let mut packed = Vec::new();
                    super::super::pack(&gaps, g, &mut packed);
                    super::super::pack(&frequencies, f, &mut packed);
                    let mut expected_docs = [0; 32];
                    let mut expected_f = [0; 32];
                    let mut expected_p = [0; 32];
                    let sum = decode(
                        &gaps,
                        &frequencies,
                        seed as u32,
                        &mut expected_docs,
                        &mut expected_f,
                        &mut expected_p,
                    );
                    for padding in [0, 7, 16] {
                        let mut bytes = packed.clone();
                        bytes.resize(bytes.len() + padding, 0xef);
                        let mut docs = [0; 32];
                        let mut freqs = [0; 32];
                        let mut positions = [0; 32];
                        let actual = fused(
                            &bytes,
                            g,
                            f,
                            seed as u32,
                            &mut docs,
                            &mut freqs,
                            &mut positions,
                        );
                        assert_eq!(actual, sum, "{g}/{f}/{padding}");
                        assert_eq!(docs, expected_docs, "{g}/{f}/{padding}");
                        assert_eq!(freqs, expected_f, "{g}/{f}/{padding}");
                        assert_eq!(positions, expected_p, "{g}/{f}/{padding}");
                    }
                }
            }
        }
    }
    #[test]
    fn randomized_against_scalar() {
        let mut seed = 0x9e3779b97f4a7c15u64;
        for width in 0..=32 {
            for _ in 0..500 {
                let mut gaps = [0u64; 32];
                let mut freqs = [0u64; 32];
                for i in 0..32 {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    gaps[i] = seed & ((1u64 << width) - 1);
                    freqs[i] = (seed >> 32) & 255;
                }
                let mut docs = [0; 32];
                let mut f = [0; 32];
                let mut p = [0; 32];
                let previous = seed as u32;
                let sum = decode(&gaps, &freqs, previous, &mut docs, &mut f, &mut p);
                let mut d = previous;
                let mut n = 0;
                for i in 0..32 {
                    d = d.wrapping_add((gaps[i] as u32).wrapping_add(1));
                    assert_eq!(docs[i], d);
                    assert_eq!(f[i], freqs[i] as u32 + 1);
                    assert_eq!(p[i], n);
                    n += f[i];
                }
                assert_eq!(sum, n);
            }
        }
    }
}
