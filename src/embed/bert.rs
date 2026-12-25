use super::weights::Weights;
use super::Shape;
use crate::error::Error;

/// ROWS and WIDE are how much of a product is worked out at once, which is what fits in the
/// registers of the processors this runs on.
const ROWS: usize = 6;
const WIDE: usize = 16;

/// Bert is the model: each layer lets the tokens of a text look at each other and then changes
/// each one by itself.
pub(super) struct Bert {
    size: usize,
    heads: usize,
    longest: usize,
    words: Vec<f32>,
    positions: Vec<f32>,
    norm: Norm,
    layers: Vec<Layer>,
}

struct Layer {
    query: Dense,
    key: Dense,
    value: Dense,
    attended: Dense,
    attended_norm: Norm,
    widen: Dense,
    narrow: Dense,
    norm: Norm,
}

struct Dense {
    weights: Panels,
    bias: Vec<f32>,
}

struct Norm {
    scale: Vec<f32>,
    bias: Vec<f32>,
}

/// Panels is a matrix cut into panels of WIDE columns, each stored row by row. The last panel is
/// filled up with zeros.
struct Panels {
    rows: usize,
    columns: usize,
    data: Vec<f32>,
}

impl Bert {
    pub fn new(shape: &Shape, weights: &Weights) -> Result<Bert, Error> {
        let size = shape.hidden_size;
        let heads = shape.num_attention_heads;
        if size == 0 || heads == 0 || size % heads != 0 || shape.max_position_embeddings < 3 {
            return Err(Error::Store("config.json: no BERT has this shape".into()));
        }
        let words = weights.rows("embeddings.word_embeddings.weight");
        let mut positions = weights.get(
            "embeddings.position_embeddings.weight",
            &[shape.max_position_embeddings, size],
        )?;
        // A text is all of the first of two types, which adds the same to every token.
        let types = weights.get("embeddings.token_type_embeddings.weight", &[2, size])?;
        for position in positions.chunks_exact_mut(size) {
            add(position, &types[..size]);
        }
        let layers = (0..shape.num_hidden_layers).map(|n| {
            let name = |part: &str| format!("encoder.layer.{n}.{part}");
            let dense = |part, from, to| Dense::new(weights, &name(part), from, to);
            let norm = |part| Norm::new(weights, &name(part), size);
            let wide = shape.intermediate_size;
            Ok(Layer {
                query: dense("attention.self.query", size, size)?,
                key: dense("attention.self.key", size, size)?,
                value: dense("attention.self.value", size, size)?,
                attended: dense("attention.output.dense", size, size)?,
                attended_norm: norm("attention.output.LayerNorm")?,
                widen: dense("intermediate.dense", size, wide)?,
                narrow: dense("output.dense", wide, size)?,
                norm: norm("output.LayerNorm")?,
            })
        });
        Ok(Bert {
            size,
            heads,
            longest: shape.max_position_embeddings,
            words: weights.get("embeddings.word_embeddings.weight", &[words, size])?,
            positions,
            norm: Norm::new(weights, "embeddings.LayerNorm", size)?,
            layers: layers.collect::<Result<_, Error>>()?,
        })
    }

    /// Known is how many tokens the model has a meaning for.
    pub fn known(&self) -> usize {
        self.words.len() / self.size
    }

    /// Longest is how many tokens the model reads.
    pub fn longest(&self) -> usize {
        self.longest
    }

    /// Run gives the vector of a text's tokens.
    pub fn run(&self, tokens: &[usize]) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: Embedder::open refuses a processor without these features.
        return unsafe { self.run_avx2(tokens) };
        #[cfg(not(target_arch = "x86_64"))]
        self.run_here(tokens)
    }

    /// The functions this calls are inlined into it, and so are compiled for these features.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_avx2(&self, tokens: &[usize]) -> Vec<f32> {
        self.run_here(tokens)
    }

    #[inline(always)]
    fn run_here(&self, tokens: &[usize]) -> Vec<f32> {
        let size = self.size;
        let mut text = Vec::with_capacity(tokens.len() * size);
        for token in tokens {
            text.extend_from_slice(&self.words[token * size..][..size]);
        }
        add(&mut text, &self.positions);
        self.norm.apply(&mut text);
        for layer in &self.layers {
            let attended = layer.attended.apply(&self.attend(layer, &text));
            add(&mut text, &attended);
            layer.attended_norm.apply(&mut text);
            let mut wide = layer.widen.apply(&text);
            for x in &mut wide {
                *x = gelu(*x);
            }
            add(&mut text, &layer.narrow.apply(&wide));
            layer.norm.apply(&mut text);
        }
        text.truncate(size);
        let length = text.iter().map(|x| x * x).sum::<f32>().sqrt();
        text.iter().map(|x| x / length).collect()
    }

    /// Attend mixes the tokens' values, each token taking most from those whose keys fit its
    /// query. Every head does so with a part of the numbers.
    #[inline(always)]
    fn attend(&self, layer: &Layer, text: &[f32]) -> Vec<f32> {
        let (size, count) = (self.size, text.len() / self.size);
        let part = size / self.heads;
        let queries = layer.query.apply(text);
        let keys = layer.key.apply(text);
        let values = layer.value.apply(text);
        let mut mixed = vec![0.0; text.len()];
        for head in 0..self.heads {
            let at = |token: usize, n: usize| token * size + head * part + n;
            let query: Vec<f32> = (0..count)
                .flat_map(|token| &queries[at(token, 0)..][..part])
                .copied()
                .collect();
            let key = Panels::new(part, count, |n, token| keys[at(token, n)]);
            let mut shares = key.multiply(&query);
            for row in shares.chunks_exact_mut(count) {
                softmax(row, 1.0 / (part as f32).sqrt());
            }
            let value = Panels::new(count, part, |token, n| values[at(token, n)]);
            let result = value.multiply(&shares);
            for (token, row) in result.chunks_exact(part).enumerate() {
                mixed[at(token, 0)..][..part].copy_from_slice(row);
            }
        }
        mixed
    }
}

impl Dense {
    fn new(weights: &Weights, name: &str, from: usize, to: usize) -> Result<Dense, Error> {
        // The file has a row for each number that comes out.
        let matrix = weights.get(&format!("{name}.weight"), &[to, from])?;
        Ok(Dense {
            weights: Panels::new(from, to, |row, column| matrix[column * from + row]),
            bias: weights.get(&format!("{name}.bias"), &[to])?,
        })
    }

    #[inline(always)]
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut out = self.weights.multiply(x);
        for row in out.chunks_exact_mut(self.bias.len()) {
            add(row, &self.bias);
        }
        out
    }
}

impl Norm {
    fn new(weights: &Weights, name: &str, size: usize) -> Result<Norm, Error> {
        Ok(Norm {
            scale: weights.get(&format!("{name}.weight"), &[size])?,
            bias: weights.get(&format!("{name}.bias"), &[size])?,
        })
    }

    #[inline(always)]
    fn apply(&self, x: &mut [f32]) {
        let size = self.scale.len();
        for row in x.chunks_exact_mut(size) {
            let mean = row.iter().sum::<f32>() / size as f32;
            let spread = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / size as f32;
            let unit = 1.0 / (spread + 1e-12).sqrt();
            for ((x, scale), bias) in row.iter_mut().zip(&self.scale).zip(&self.bias) {
                *x = (*x - mean) * unit * scale + bias;
            }
        }
    }
}

impl Panels {
    #[inline(always)]
    fn new(rows: usize, columns: usize, at: impl Fn(usize, usize) -> f32) -> Panels {
        let mut data = vec![0.0; columns.div_ceil(WIDE) * rows * WIDE];
        for (panel, out) in data.chunks_exact_mut(rows * WIDE).enumerate() {
            let first = panel * WIDE;
            for (row, out) in out.chunks_exact_mut(WIDE).enumerate() {
                for (column, out) in (first..columns).zip(out) {
                    *out = at(row, column);
                }
            }
        }
        Panels {
            rows,
            columns,
            data,
        }
    }

    /// Multiply gives `left` times this matrix, row by row.
    #[inline(always)]
    fn multiply(&self, left: &[f32]) -> Vec<f32> {
        let count = left.len() / self.rows;
        let mut out = vec![0.0; count * self.columns];
        let mut top = 0;
        while top < count {
            // Blocks of three and four rows compile to code that is several times slower.
            let rows = match count - top {
                ROWS.. => ROWS,
                2.. => 2,
                _ => 1,
            };
            let left = &left[top * self.rows..][..rows * self.rows];
            let out = &mut out[top * self.columns..];
            for (panel, right) in self.data.chunks_exact(self.rows * WIDE).enumerate() {
                let first = panel * WIDE;
                let wide = WIDE.min(self.columns - first);
                let out = &mut out[first..];
                match rows {
                    ROWS => self.block::<ROWS>(left, right, wide, out),
                    2 => self.block::<2>(left, right, wide, out),
                    _ => self.block::<1>(left, right, wide, out),
                }
            }
            top += rows;
        }
        out
    }

    /// Block multiplies N rows with the first `wide` columns of a panel, keeping every sum in a
    /// register.
    #[inline(always)]
    fn block<const N: usize>(&self, left: &[f32], right: &[f32], wide: usize, out: &mut [f32]) {
        let rows: [&[f32]; N] = std::array::from_fn(|n| &left[n * self.rows..][..self.rows]);
        let mut sums = [[0.0f32; WIDE]; N];
        for (i, right) in right.chunks_exact(WIDE).enumerate().take(self.rows) {
            let right: &[f32; WIDE] = right.try_into().unwrap();
            for n in 0..N {
                let x = rows[n][i];
                for j in 0..WIDE {
                    sums[n][j] = x.mul_add(right[j], sums[n][j]);
                }
            }
        }
        for (n, sums) in sums.iter().enumerate() {
            out[n * self.columns..][..wide].copy_from_slice(&sums[..wide]);
        }
    }
}

#[inline(always)]
fn add(to: &mut [f32], what: &[f32]) {
    for (to, what) in to.iter_mut().zip(what) {
        *to += what;
    }
}

#[inline(always)]
fn softmax(row: &mut [f32], scale: f32) {
    let most = row.iter().copied().fold(f32::MIN, f32::max);
    for x in row.iter_mut() {
        *x = exp((*x - most) * scale);
    }
    let sum: f32 = row.iter().sum();
    for x in row.iter_mut() {
        *x /= sum;
    }
}

/// Gelu is x times the chance that a normal number is below x, by formula 7.1.26 of Abramowitz and
/// Stegun, which is exact to 1.5e-7.
#[inline(always)]
fn gelu(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / 0.327_591_1f32.mul_add(z, 1.0);
    let tail = 1.061_405_4f32
        .mul_add(t, -1.453_152)
        .mul_add(t, 1.421_413_7)
        .mul_add(t, -0.284_496_74)
        .mul_add(t, 0.254_829_6);
    let erf = 1.0 - tail * t * exp(-z * z);
    0.5 * x * (1.0 + erf.copysign(x))
}

/// Exp is the standard one to about seven digits, in a form that is worked out for many numbers at
/// once: 2 to a whole power, times a polynomial for the rest.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let power = (x * std::f32::consts::LOG2_E).round_ties_even();
    // ln 2 in two parts, so that the product with the first is exact.
    let rest = (-power).mul_add(1.428_606_8e-6, (-power).mul_add(0.693_145_75, x));
    let polynomial = 1.987_569_1e-4f32
        .mul_add(rest, 1.398_199_9e-3)
        .mul_add(rest, 8.333_452e-3)
        .mul_add(rest, 4.166_579_6e-2)
        .mul_add(rest, 1.666_666_5e-1)
        .mul_add(rest, 0.5)
        .mul_add(rest, 1.0)
        .mul_add(rest, 1.0);
    polynomial * f32::from_bits(((power as i32 + 127) << 23) as u32)
}
