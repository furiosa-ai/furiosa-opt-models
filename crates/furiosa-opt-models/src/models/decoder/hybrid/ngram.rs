//! The embeddings of runs of tokens that a decoder adds to its rows, looked up on the host: a table
//! of one row for each hashed run.
//!
//! - The table stays in its checkpoint's files: a call copies the rows of its runs out of it, and
//!   only those reach the device.
//! - A run may begin before the call, so the host keeps each request's last tokens by the recurrent
//!   entry it writes.

use crate::Error;
use crate::checkpoint::{Load, Loader};
use crate::tensor::{Dtype, Tensor, host};
use furiosa_opt_kernels::models::decoder::qwen4_exp::Hidden;
use furiosa_opt_kernels::tensor::memory::{Memory, Patch, Transfer, Visit};
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

/// Tokens before a row's own that its longest run holds.
pub(super) const CONTEXT: usize = 2;
/// Rows of the table for the runs of each length, two tokens and three.
const HEADS: usize = 8;
const RUNS: usize = CONTEXT * HEADS;

/// A row's token and those before it, the nearest first.
type Run = [u32; CONTEXT + 1];

/// The table of a model in any memory; an update holds none, and leaves the model's as it is.
#[derive(Clone, Debug)]
pub(crate) struct Lookup(pub(super) Option<Arc<Table>>);

impl Transfer for Lookup {
    type In<X: Memory> = Self;

    fn map<'a, Old: Memory, New: Memory, V: Visit<'a, Old, New>>(
        from: &'a Self,
        _: &mut V,
    ) -> Result<Self, V::Error> {
        Ok(from.clone())
    }

    fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut V,
    ) -> Result<(), V::Error> {
        Ok(())
    }
}

/// An update holds no table: one that names its tensors is refused, as nothing reads them.
impl Load for Lookup {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        if loader.is_optional() {
            return Ok(Self(None));
        }
        let end = end(loader)?;
        let tensors = &loader.checkpoint().tensors;
        // The language model lies at the root, or beside a vision tower.
        let modules = ["model.language_model", "model"]
            .map(|language| format!("{language}.layers.1.ple.ple_embedding"));
        let held = |module: &&String| tensors.keys().any(|name| name.starts_with(*module));
        let module = modules.iter().find(held).unwrap_or(&modules[0]);
        let table = loader.field(module, |l| table(l, end))?;
        Ok(Self(Some(Arc::new(table))))
    }
}

/// Which rows of the table a run takes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Hash {
    multipliers: [i64; CONTEXT + 1],
    /// Rows that a head hashes into, and the first of them.
    heads: [(i64, i64); RUNS],
    /// The token that ends a text, which no run reaches past.
    end: u32,
}

impl Hash {
    fn rows(&self, [own, first, second]: Run) -> [usize; RUNS] {
        let second = if first == self.end { self.end } else { second };
        let mix = |at: usize, token: u32| i64::from(token).wrapping_mul(self.multipliers[at]);
        let two = mix(0, own) ^ mix(1, first);
        let three = two ^ mix(2, second);
        std::array::from_fn(|head| {
            let (size, offset) = self.heads[head];
            ([two, three][head / HEADS].rem_euclid(size) + offset) as usize
        })
    }
}

/// The FP8 table `[rows, width]` of a checkpoint in shards, under one scale.
#[derive(Debug)]
pub(crate) struct Table {
    hash: Hash,
    shards: Vec<Tensor<host::Storage>>,
    /// Rows of every shard but the last.
    rows: usize,
    width: usize,
    /// Each FP8 code's BF16 value.
    values: [[u8; 2]; 256],
}

impl Table {
    /// A table of `shards`, FP8 `[rows, width]` each, of as many rows but for the last; every row
    /// that `hash` names lies in them.
    fn new(hash: Hash, shards: Vec<Tensor<host::Storage>>, scale: f32) -> Self {
        let &[rows, width] = shards[0].shape() else {
            unreachable!("a shard is a matrix");
        };
        Self {
            hash,
            shards,
            rows,
            width,
            values: std::array::from_fn(|code| {
                let code = <f8e4m3 as ScalarBytes>::from_le_bytes(&[code as u8]);
                bf16::from_f32(code.to_f32() * scale)
                    .to_bits()
                    .to_le_bytes()
            }),
        }
    }

    /// Bytes of a run's embedding.
    pub(super) fn bytes(&self) -> usize {
        RUNS * self.width * size_of::<bf16>()
    }

    /// The run of each row of a call, whose `sequences` are their rows among its `tokens`, the
    /// positions they held before and the recurrent entry they write. `recent` holds the last tokens
    /// of each entry's request, the nearest first, and takes those of the call.
    pub(super) fn runs(
        &self,
        tokens: &[u32],
        sequences: impl IntoIterator<Item = (Range<usize>, usize, usize)>,
        recent: &mut [[u32; CONTEXT]],
    ) -> Vec<Run> {
        let mut runs = Vec::with_capacity(tokens.len());
        for (rows, past, entry) in sequences {
            let held = recent[entry];
            let mut before: [u32; CONTEXT] = std::array::from_fn(|back| {
                if back < past {
                    held[back]
                } else {
                    self.hash.end
                }
            });
            for &token in &tokens[rows] {
                let [first, second] = before;
                runs.push([token, first, second]);
                before = [token, first];
            }
            recent[entry] = before;
        }
        runs
    }

    /// The BF16 embedding of each of `runs`, zeros for none.
    pub(super) fn embed(&self, runs: &[Option<Run>]) -> Result<HostBuffer, Error> {
        /// Rows of a task, so that a call of few does not wait for many threads.
        const TASK: usize = 8;
        let mut embedded = HostBuffer::zero(runs.len() * self.bytes())?;
        let rows = embedded.par_chunks_exact_mut(self.bytes()).zip(runs);
        rows.with_min_len(TASK).for_each(|(row, run)| {
            let Some(run) = run else { return };
            // Every head's codes are prefetched before the first is read, so their misses overlap.
            let heads = self.hash.rows(*run).map(|place| {
                let shard = (place / self.rows).min(self.shards.len() - 1);
                let from = (place - shard * self.rows) * self.width;
                let codes = &self.shards[shard].bytes()[from..from + self.width];
                #[cfg(target_arch = "x86_64")]
                for line in codes.chunks(64) {
                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                    // SAFETY: a prefetch of memory that `line` borrows reads nothing.
                    unsafe { _mm_prefetch(line.as_ptr().cast(), _MM_HINT_T0) };
                }
                codes
            });
            for (part, codes) in row.chunks_exact_mut(self.bytes() / RUNS).zip(heads) {
                for (value, &code) in part.as_chunks_mut().0.iter_mut().zip(codes) {
                    *value = self.values[usize::from(code)];
                }
            }
        });
        Ok(embedded)
    }
}

fn table(loader: &mut Loader<'_>, end: u32) -> Result<Table, Error> {
    let l = loader;
    let multipliers = integers::<{ CONTEXT + 1 }>(l, "layer_multipliers")?;
    let sizes = integers::<RUNS>(l, "ngram_heads_vocab_sizes")?;
    let offsets = integers::<RUNS>(l, "ngram_heads_offsets")?;

    let width = Hidden::SIZE / RUNS;
    let (mut shards, mut rows, mut held) = (Vec::new(), None, 0);
    loop {
        let leaf = format!("ngram_embedding.shard_{}.weight", shards.len());
        let found = match shards.is_empty() {
            true => l.field(&leaf, Loader::header).map(Some)?,
            false => l.field(&leaf, |l| {
                let more = l.checkpoint().tensors.contains_key(&l.name());
                more.then(|| l.header()).transpose()
            })?,
        };
        let Some((name, (dtype, shape))) = found else {
            break;
        };
        // Every shard but the last is as long as the first.
        let full = rows.is_none_or(|rows| held == shards.len() * rows);
        match (dtype, shape) {
            (Dtype::F8E4M3, &[own, stored])
                if stored == width && own > 0 && full && rows.is_none_or(|rows| own <= rows) =>
            {
                rows = rows.or(Some(own));
                held += own;
            }
            _ => {
                let reason =
                    format!("the decoder reads FP8 shards [rows, {width}] of equal length");
                return Err(Error::InvalidData { name, reason });
            }
        }
        shards.push(l.stored(&name));
    }
    let inside = |(&size, &offset): (&i64, &i64)| {
        size > 0 && offset >= 0 && (offset as usize).saturating_add(size as usize) <= held
    };
    if !sizes.iter().zip(&offsets).all(inside) {
        return Err(Error::InvalidData {
            name: l.field("ngram_heads_offsets", |l| l.name()),
            reason: format!("a head lies outside the {held} rows"),
        });
    }
    let (name, scale) = l.field("ngram_embedding.weight_scale", Loader::tensor)?;
    let scale = match (scale.dtype(), scale.shape()) {
        (Dtype::Bf16, [1]) => scale.scales().map(|scale| scale[0]),
        _ => Err("the table has one BF16 scale".into()),
    }
    .map_err(|reason| Error::InvalidData { name, reason })?;
    let hash = Hash {
        multipliers,
        heads: std::array::from_fn(|at| (sizes[at], offsets[at])),
        end,
    };
    Ok(Table::new(hash, shards, scale))
}

/// The I64 tensor `leaf` of `N` values.
fn integers<const N: usize>(loader: &mut Loader<'_>, leaf: &str) -> Result<[i64; N], Error> {
    let (name, tensor) = loader.field(leaf, Loader::tensor)?;
    let (words, _) = tensor.data().as_chunks::<8>();
    let values: Result<[i64; N], _> = (words.iter().copied().map(i64::from_le_bytes))
        .collect::<Vec<_>>()
        .try_into();
    (values.ok().filter(|_| tensor.dtype() == Dtype::I64)).ok_or_else(|| Error::InvalidData {
        name,
        reason: format!("the decoder reads I64 [{N}]"),
    })
}

/// The token that ends a text, the first that the language model's config lists.
fn end(loader: &Loader<'_>) -> Result<u32, Error> {
    let (document, config) = loader.document();
    let text = config.get("text_config").unwrap_or(config);
    let end = &text["eos_token_id"];
    (end.get(0).unwrap_or(end).as_u64())
        .and_then(|end| u32::try_from(end).ok())
        .ok_or_else(|| Error::InvalidData {
            name: format!("{document}:eos_token_id"),
            reason: "the lookup needs a token".into(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpoint;
    use serde_json::json;

    const END: u32 = 248_044;

    /// The rows that Transformers' `Qwen4ExpTextNGramEmbedding` takes under the hash of the
    /// published four-chip checkpoint, around tokens that end a text.
    #[test]
    fn hashes_as_the_reference() {
        let sizes = [
            20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
            20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
            20_000_161, 20_000_171,
        ];
        let hash = Hash {
            multipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            heads: std::array::from_fn(|at| (sizes[at], sizes[..at].iter().sum())),
            end: END,
        };
        let tokens = [9707, 11, 1879, END, 785, 3974, END, END, 13_876];
        let of = |at: usize| {
            let before = |back: usize| at.checked_sub(back).map_or(END, |at| tokens[at]);
            let rows = hash.rows([tokens[at], before(1), before(2)]);
            [rows[0], rows[7], rows[8], rows[15]]
        };
        for (at, want) in [
            (0, [16_410_909, 152_932_897, 169_641_436, 300_984_276]),
            (1, [18_158_303, 159_566_246, 175_132_467, 307_699_687]),
            (3, [18_827_606, 142_052_741, 163_793_416, 318_943_450]),
            (4, [15_577_408, 153_166_043, 170_379_721, 310_984_051]),
            (5, [18_881_955, 148_956_177, 166_760_896, 309_764_575]),
            (7, [9_663_979, 151_022_725, 170_054_832, 300_986_548]),
            (8, [12_644_855, 142_540_469, 166_379_871, 304_978_140]),
        ] {
            assert_eq!(of(at), want, "token {at}");
        }
    }

    /// A table of 48 rows of 2 codes in shards of 20, 20 and 8, each head on three rows of its own.
    fn table() -> Table {
        let shards = [0..20u8, 20..40, 40..48].map(|rows| {
            let shape = vec![rows.len(), 2];
            let bytes = rows.flat_map(|row| [row, row + 0x80]).collect();
            Tensor::<host::Storage>::from_bytes(bytes, shape, Dtype::F8E4M3).unwrap()
        });
        let hash = Hash {
            multipliers: [5, 3, 7],
            heads: std::array::from_fn(|head| (3, head as i64 * 3)),
            end: 9,
        };
        Table::new(hash, shards.into(), 0.5)
    }

    /// An embedding joins the rows of its run, whichever shard holds them, and is zero for none.
    #[test]
    fn embeds_rows_across_shards() {
        let table = table();
        assert_eq!(table.bytes(), 64);
        let runs = [[1, 9, 9], [8, 1, 9], [2, 6, 9]];
        let rows: Vec<_> = runs.into_iter().map(Some).chain([None]).collect();
        let embedded = table.embed(&rows).unwrap();
        for (row, run) in embedded.chunks_exact(64).zip(runs) {
            for (pair, place) in row.chunks_exact(4).zip(table.hash.rows(run)) {
                let code = <f8e4m3 as ScalarBytes>::from_le_bytes(&[place as u8]).to_f32();
                let want = [0.5, -0.5].map(|by| bf16::from_f32(code * by).to_bits().to_le_bytes());
                assert_eq!(pair, want.as_flattened());
            }
        }
        assert!(embedded[192..].iter().all(|&byte| byte == 0));
    }

    /// Each row's run holds the tokens before it, wherever the calls cut the text: whole, in chunks, a
    /// token a call, and beside other requests. An entry that a new request takes starts afresh.
    #[test]
    fn joins_runs_across_calls() {
        let table = table();
        let text = [1, 8, 6, 2, 7, 3, 9, 4];
        let whole: Vec<Run> = (0..text.len())
            .map(|at| {
                let before = |back| at.checked_sub(back).map_or(9, |at| text[at]);
                [text[at], before(1), before(2)]
            })
            .collect();
        for cuts in [&[8][..], &[1, 7], &[2, 6], &[5, 1, 1, 1], &[1; 8]] {
            // Entry 1 held another request.
            let mut recent = vec![[5, 5]; 3];
            let (mut runs, mut past) = (Vec::new(), 0);
            for &len in cuts {
                // Another request decodes in entry 2, ahead of this one in the call.
                let tokens = [&[4], &text[past..past + len]].concat();
                let sequences = [(0..1, 6, 2), (1..1 + len, past, 1)];
                let own = table.runs(&tokens, sequences, &mut recent);
                runs.extend_from_slice(&own[1..]);
                past += len;
            }
            assert_eq!(runs, whole, "{cuts:?}");
            assert_eq!(recent[1], [4, 9], "{cuts:?}");
        }
    }

    /// A call of several sequences keeps the last tokens of each in the entry it writes.
    #[test]
    fn keeps_the_last_tokens_of_each_request() {
        let mut recent = vec![[0; CONTEXT]; 4];
        let sequences = [(0..3, 0, 2), (3..4, 0, 1)];
        table().runs(&[1, 2, 3, 6], sequences, &mut recent);
        assert_eq!(recent, [[0, 0], [6, 9], [3, 2], [0, 0]]);
        // Entry 1's request, of one token, sees nothing before it.
        let runs = table().runs(&[7, 8], [(0..1, 1, 1), (1..2, 3, 2)], &mut recent);
        assert_eq!(runs, [[7, 6, 9], [8, 3, 2]]);
    }

    fn load(checkpoint: &Checkpoint) -> Result<Lookup, Error> {
        Loader::new(checkpoint).load_at("")
    }

    /// A table of 48 rows in shards of 20, 20 and 8, each head on three rows of its own.
    fn stored() -> Checkpoint {
        const TABLE: &str = "model.language_model.layers.1.ple.ple_embedding";
        let tensor = |bytes: Vec<u8>, shape: Vec<usize>, dtype| {
            Tensor::<host::Storage>::from_bytes(bytes, shape, dtype).unwrap()
        };
        let integers = |values: Vec<i64>| {
            let bytes = values.iter().flat_map(|value| value.to_le_bytes());
            tensor(bytes.collect(), vec![values.len()], Dtype::I64)
        };
        let scale = bf16::from_f32(0.5).to_bits().to_le_bytes().into();
        let shard = |rows: usize| {
            let shape = [rows, Hidden::SIZE / RUNS];
            tensor(vec![1; shape.iter().product()], shape.into(), Dtype::F8E4M3)
        };
        let tensors = [
            ("layer_multipliers", integers(vec![5, 3, 7])),
            ("ngram_heads_vocab_sizes", integers(vec![3; RUNS])),
            (
                "ngram_heads_offsets",
                integers((0..RUNS as i64).map(|head| head * 3).collect()),
            ),
            (
                "ngram_embedding.weight_scale",
                tensor(scale, vec![1], Dtype::Bf16),
            ),
            ("ngram_embedding.shard_0.weight", shard(20)),
            ("ngram_embedding.shard_1.weight", shard(20)),
            ("ngram_embedding.shard_2.weight", shard(8)),
        ];
        Checkpoint {
            configs: [(
                "config.json".into(),
                json!({"text_config": {"eos_token_id": [9, 4]}}),
            )]
            .into(),
            tensors: (tensors.into_iter())
                .map(|(name, tensor)| (format!("{TABLE}.{name}"), tensor))
                .collect(),
        }
    }

    /// A table that lacks a part, or whose heads reach past it, is refused by name.
    #[test]
    fn refuses_a_malformed_table() {
        load(&stored()).unwrap();
        let named = |checkpoint: &Checkpoint, part: &str| {
            let mut names = checkpoint.tensors.keys();
            names.find(|name| name.ends_with(part)).unwrap().clone()
        };
        for part in [
            "layer_multipliers",
            "shard_0.weight",
            "weight_scale",
            "heads_offsets",
        ] {
            let mut checkpoint = stored();
            let name = named(&checkpoint, part);
            checkpoint.tensors.remove(&name);
            let error = load(&checkpoint).err().unwrap();
            assert!(
                matches!(&error, Error::Missing(names) if names == &[name]),
                "{error:?}"
            );
        }
        let mut checkpoint = stored();
        checkpoint
            .tensors
            .remove(&named(&checkpoint, "shard_2.weight"));
        let error = load(&checkpoint).err().unwrap();
        assert!(
            matches!(&error, Error::InvalidData { name, .. } if name.ends_with("heads_offsets"))
        );
    }
}
