//! What the hybrid decoders' checkpoints share: layers whose kinds alternate, three recurrent ones and
//! then one of attention, and a head of a part of the vocabulary on each chip.

mod qwen3_5;
mod qwen3_5_moe;
mod qwen4_exp;

use crate::Error;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Checkpoint, Loader, Reader};
use crate::tensor::{Dtype, Tensor, host};
use furiosa_opt_kernels::models::decoder::qwen3_5::score::{self, Block, ByPass, STEP, StreamTile};
use furiosa_opt_kernels::modules::elementwise::Add;
use furiosa_opt_kernels::modules::transformer::PreNorm;
use furiosa_opt_std::prelude::*;
use std::iter;

/// Layers of a period, of which the last one attends.
const PERIOD: usize = 4;
/// Side of a block of FP8 codes under one stored scale.
const BLOCK: usize = 128;

/// Loads a decoder, whose vision tower and draft head are unused.
fn root<T>(
    loader: &mut Loader<'_>,
    load: impl FnOnce(&mut Loader<'_>) -> Result<T, Error>,
) -> Result<T, Error> {
    loader.strict(|l| {
        l.ignore("model.visual");
        l.ignore("mtp");
        load(l)
    })
}

/// The module of the language model: the root's own, or its part beside a vision tower.
fn language(source: &Checkpoint) -> &'static str {
    const NESTED: &str = "model.language_model";
    match (source.tensors.keys()).any(|name| name.starts_with(NESTED)) {
        true => NESTED,
        false => "model",
    }
}

/// Runs `visit` for the stack of the language model's recurrent layers.
fn recurrent<R>(loader: &mut Loader<'_>, visit: impl FnOnce(&mut Loader<'_>) -> R) -> R {
    let name = |at| format!("layers.{}", at / (PERIOD - 1) * PERIOD + at % (PERIOD - 1));
    loader.field(language(loader.checkpoint()), |l| l.stacked_at(name, visit))
}

/// Runs `visit` for the stack of the language model's attention layers.
fn attention<R>(loader: &mut Loader<'_>, visit: impl FnOnce(&mut Loader<'_>) -> R) -> R {
    let name = |at| format!("layers.{}", at * PERIOD + PERIOD - 1);
    loader.field(language(loader.checkpoint()), |l| l.stacked_at(name, visit))
}

/// A layer of its norm and mixer, then its norm and MLP.
fn layer<Mixer, Mlp, Norm>(
    (((input_layernorm, self_attn), post_attention_layernorm), mlp): (((Norm, Mixer), Norm), Mlp),
) -> PreNorm<Mixer, Mlp, Norm, Add> {
    PreNorm {
        input_layernorm,
        self_attn,
        attention_add: Add,
        post_attention_layernorm,
        mlp,
        mlp_add: Add,
    }
}

fn to_bf16(values: Vec<f32>) -> Vec<bf16> {
    values.into_iter().map(bf16::from_f32).collect()
}

/// A reader of the float tensor `name` of `shape` below the current name, as BF16.
fn bf16s(loader: &mut Loader<'_>, name: &str, shape: &[usize]) -> Result<Reader<Vec<bf16>>, Error> {
    Ok(loader.field(name, |l| l.floats(shape))?.map(to_bf16))
}

/// The leaf that every chip holds whole: what `of` makes of the float tensor `name` of `shape`.
fn whole<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
    loader: &mut Loader<'_>,
    name: &str,
    shape: &[usize],
    of: impl Fn(Vec<f32>) -> Vec<D> + Copy + Send + Sync + 'static,
) -> Result<Source<D, C, S>, Error> {
    let chips = move |values| of(values).repeat(C::SIZE);
    loader.field(name, |l| l.leaf(|l| Ok(l.floats(shape)?.map(chips))))
}

/// The gains whose offsets from one a checkpoint stores.
fn gains(offsets: Vec<f32>) -> Vec<f32> {
    offsets.into_iter().map(|offset| 1.0 + offset).collect()
}

/// The codes of the FP8 matrix `name` of `shape`, and a reader of its scales, one a block.
fn block_scaled(
    loader: &mut Loader<'_>,
    name: &str,
    shape: [usize; 2],
) -> Result<(Tensor<host::Storage>, Reader<Vec<f32>>), Error> {
    loader.field(name, |l| {
        let (weight, dtype) = l.field("weight", |l| l.expect_shape(&shape))?;
        if dtype != Dtype::F8E4M3 {
            return Err(Error::InvalidData {
                name: weight,
                reason: format!("stored as {dtype}, the decoder reads FP8"),
            });
        }
        let grid = shape.map(|side| side / BLOCK);
        let scales = l.field("weight_scale_inv", |l| {
            l.reader(
                |dtype, stored| {
                    Loader::same_shape(stored, &grid)?;
                    Loader::float(dtype)
                },
                |view| view.scales(),
            )
        })?;
        Ok((l.stored(&weight), scales))
    })
}

/// The BF16 head of `V` tokens a chip, padded, from what `of` makes of the whole one of `shape`, the
/// hidden features of each token.
fn head<H: AxisName, V: AxisName, C: M + 'static>(
    loader: &mut Loader<'_>,
    shape: &[usize],
    of: fn(Vec<f32>) -> Vec<bf16>,
) -> Result<Source<bf16, C, ByPass<H, V>>, Error> {
    loader.leaf(|l| {
        let whole = l.field("lm_head.weight", |l| l.floats(shape))?;
        Ok(whole.map(move |whole| {
            let whole = of(whole);
            pack_rows::<H, V>(whole.chunks(whole.len() / C::SIZE))
        }))
    })
}

/// No bias, and the least one for a row past a chip's last token.
fn head_bias<V: AxisName, C: M + 'static>(
    loader: &mut Loader<'_>,
    tokens: usize,
) -> Result<Source<f32, C, m![V]>, Error> {
    loader.constant(|_| {
        Ok(Reader::new(move || {
            Ok(by_token::<V, _>((tokens, C::SIZE), |_| 0.0, f32::MIN))
        }))
    })
}

/// The larger rank is the earlier token's, whichever chip scores it.
fn head_ranks<V: AxisName, C: M + 'static>(
    loader: &mut Loader<'_>,
    tokens: usize,
) -> Result<Source<i32, C, m![V]>, Error> {
    let rank = move |token| (tokens - 1 - token) as i32;
    loader.constant(|_| {
        Ok(Reader::new(move || {
            Ok(by_token::<V, _>((tokens, C::SIZE), rank, 0))
        }))
    })
}

/// `of` each token that a chip scores, chip by chip, and `padding` past a chip's last one.
fn by_token<V: AxisName, D: Clone>(
    (tokens, chips): (usize, usize),
    of: impl Fn(usize) -> D,
    padding: D,
) -> Vec<D> {
    let half = tokens / chips;
    (0..chips)
        .flat_map(|chip| {
            let own = (chip * half..(chip + 1) * half).map(&of);
            own.chain(iter::repeat_n(padding.clone(), V::SIZE - half))
        })
        .collect()
}

/// Each chip's `rows` of `H` features as [`ByPass`] orders the `V` rows of a head; those past a
/// chip's last one are zero.
fn pack_rows<'a, H: AxisName, V: AxisName>(rows: impl Iterator<Item = &'a [bf16]>) -> Vec<bf16> {
    let (pass, block) = (score::Pass::<H, V>::SIZE, Block::<H, V>::SIZE);
    let part = StreamTile::<H>::SIZE;
    let packed_pass = pass * V::SIZE / block * H::SIZE;
    let chips: Vec<_> = rows.collect();
    let mut packed = vec![bf16::from_bits(0); chips.len() * V::SIZE * H::SIZE];
    std::thread::scope(|scope| {
        for (at, out) in packed.chunks_mut(packed_pass).enumerate() {
            let (chip, at) = (chips[at / (block / pass)], at % (block / pass));
            scope.spawn(move || {
                let mut out = out.chunks_exact_mut(part);
                for run in (at * pass..(at + 1) * pass).step_by(STEP) {
                    for (group, part) in (0..V::SIZE / block)
                        .flat_map(|group| (0..H::SIZE / part).map(move |part| (group, part)))
                    {
                        for (row, out) in (group * block + run..).take(STEP).zip(&mut out) {
                            let from = row * H::SIZE + part * out.len();
                            if let Some(features) = chip.get(from..from + out.len()) {
                                out.copy_from_slice(features);
                            }
                        }
                    }
                }
            });
        }
    });
    packed
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::checkpoint::TensorView;
    use crate::checkpoint::transfer::Layer;

    /// What the checkpoint gives layer `at` of `leaf`, chip after chip; a leaf that is no stack has
    /// one.
    pub(super) fn read<D: MaterializableScalar, C: M + 'static, E: M + 'static>(
        leaf: &Source<D, C, E>,
        at: usize,
    ) -> HostBuffer {
        match &leaf.layers()[at] {
            Layer::Stored(read) => read.read().unwrap(),
            _ => panic!("the checkpoint stores layer {at}"),
        }
    }

    /// The checkpoint `name` of the hub's cache at `revision`; a cache without it skips the test.
    pub(super) fn published(name: &str, revision: &str) -> Option<Checkpoint> {
        let home = std::env::var_os("HF_HOME").map(PathBuf::from);
        let home = home.unwrap_or_else(|| std::env::home_dir().unwrap().join(".cache/huggingface"));
        let stored = format!(
            "hub/models--{}/snapshots/{revision}",
            name.replace('/', "--")
        );
        let snapshot = home.join(stored);
        if !snapshot.is_dir() {
            eprintln!("skipped: the hub's cache holds no {name}");
            return None;
        }
        Some(Checkpoint::open(snapshot).unwrap())
    }

    /// A head's rows lie as [`ByPass`] says, those a chip lacks as zeros.
    #[test]
    fn packs_a_head_in_its_type_order() {
        axes![Row = 8192, Feature = 5120];
        let held = Row::SIZE - 192;
        let whole: Vec<bf16> = (0..held * Feature::SIZE)
            // Finite values alone: a NaN differs from itself.
            .map(|at| bf16::from_bits((at % 32633) as u16))
            .collect();
        let packed = pack_rows::<Feature, Row>(iter::once(&whole[..]));
        let mut whole = whole;
        whole.resize(Row::SIZE * Feature::SIZE, bf16::from_bits(0));
        let host: HostTensor<bf16, m![Row, Feature]> = HostTensor::from_vec(whole);
        let want = TensorView::lay_out(host, &ByPass::<Feature, Row>::to_value());
        assert!(bf16::to_buf(&packed)[..] == want[..]);
    }
}
