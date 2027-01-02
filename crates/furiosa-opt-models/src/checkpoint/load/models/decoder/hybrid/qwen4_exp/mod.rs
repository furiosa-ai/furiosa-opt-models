//! Loads a `Qwen4ExpForConditionalGeneration` FP8 checkpoint into the Qwen4-Exp decoder.
//!
//! - Every leaf holds one weight on all chips, in the order the decoder's schedule reads.
//! - A chip holds its share of the heads and of the experts; all hold every hidden feature, in the
//!   order that [`feature`] gives them.
//! - The table of hashed token runs stays in the checkpoint's files for the host, and nothing reads
//!   the vision tower and the draft head.

mod experts;
#[cfg(test)]
mod tests;

use super::{
    BLOCK, attention, bf16s, head, head_bias, head_ranks, language, layer, recurrent, root,
    to_bf16, whole,
};
use crate::Error;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use crate::tensor::host;
use experts::experts;
use furiosa_opt_kernels::models::decoder::qwen3_5::{Dk, Dv, HybridLayers, Part, Tap};
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::{Gdn, Kind, recurrent::strengths::Gates};
use furiosa_opt_kernels::models::decoder::qwen4_exp::{
    Attention, AttnLayer, Catalog, Chips, Convolved, DeltaLayer, DeltaMixer, Feature, ForCausalLM,
    Head, Hidden, HyperConnection, KHead, LocalVocabulary, Lookup, Low, Pairs, Rank, Recalled, Rep,
    Share, Stream, Sums, Values, Vocabulary, hyper, ple::Side,
};
use furiosa_opt_kernels::modules::language::{Backbone, Embedding, Readout};
use furiosa_opt_kernels::modules::linear::Linear;
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_kernels::tensor::memory::{Depth, Memory};
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;
use std::marker::PhantomData;

/// Rows of the index projection: its query heads, then its key.
const INDEX: usize = 640;

const CHIPS: usize = Chips::SIZE;
const HIDDEN: usize = Hidden::SIZE;
const HEAD: usize = Head::SIZE;
/// Features of all residual streams.
const WIDE: usize = Stream::SIZE * HIDDEN;
/// Key features of a chip's recurrent heads.
const KEYS: usize = KHead::SIZE * Dk::SIZE;
/// Value heads of a chip.
const HEADS: usize = KHead::SIZE * Rep::SIZE;
/// Features of a chip's own value or query heads.
const OWN: usize = Recalled::SIZE;
/// Places of a slice.
const SLICE: usize = 160;
/// Places of a slice in its own block of features, and in the one that four slices share.
const PARTS: [usize; 2] = [BLOCK, SLICE - BLOCK];

/// The checkpoint's hidden feature at place `at` of the decoder's order: every slice of 160 places
/// holds a block of 128 features and a quarter of another.
fn feature(at: usize) -> usize {
    let (half, slice, within) = (at / 1280 * 1280, at % 1280 / SLICE, at % SLICE);
    match within.checked_sub(BLOCK) {
        None => half + slice * BLOCK + within,
        Some(rest) => half + 8 * BLOCK + slice * PARTS[1] + rest,
    }
}

impl Load for ForCausalLM<Catalog<host::Storage>, Lookup<host::Storage>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        root(loader, |l| {
            const TABLE: &[usize] = &[Vocabulary::SIZE, HIDDEN];
            let order = |values| ordered(to_bf16(values));
            let model = language(l.checkpoint());
            // The host reads this table for itself. Nothing takes an update of it, which is refused.
            if !l.is_optional() {
                l.ignore(&format!("{model}.layers.1.ple.ple_embedding"));
            }
            let mut children = Children::default();
            let embedding = l.field(model, |l| whole(l, "embed_tokens.weight", TABLE, order));
            let embedding = children.ask(embedding)?;
            let recurrent = children.ask(recurrent(l, delta_layers))?;
            let attention = children.ask(attention(l, attention_layers))?;
            let collapse = |l: &mut Loader<'_>| residual(l, None, Rank::SIZE).map(gate);
            let norm = children.ask(l.field(model, |l| l.field(COLLAPSE, collapse)))?;
            let head = children.ask(head::<Hidden, LocalVocabulary, _>(l, TABLE, order))?;
            let bias = children.ask(head_bias(l, Vocabulary::SIZE))?;
            let ranks = children.ask(head_ranks(l, Vocabulary::SIZE))?;
            let lookup = children.ask(l.field(model, |l| l.field("layers.1.ple", lookup)))?;

            let layers = attention.zip(recurrent);
            let readout = norm.zip(head).zip(bias.zip(ranks));
            let (((embedding, (attention, recurrent)), ((norm, head), (bias, ranks))), lookup) =
                children.node(embedding.zip(layers).zip(readout).zip(lookup))?;
            Ok(ForCausalLM {
                model: Readout(
                    Backbone {
                        embed_tokens: Embedding {
                            weight: Parameter::new(embedding),
                            features: PhantomData,
                        },
                        layers: HybridLayers {
                            attention,
                            recurrent,
                        },
                        norm,
                    },
                    Readout(Linear { weight: head, bias }, ranks),
                ),
                lookup,
            })
        })
    }
}

/// The gate behind the last layer, which passes no share on.
const COLLAPSE: &str = "hyper_connection_mixer";
const BEFORE_MIXER: &str = "attn_hyper_connection";
const BEFORE_EXPERTS: &str = "mlp_hyper_connection";
const INJECT: &str = "block_inject_weight.weight";

fn delta_layers<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<DeltaLayer<(Depth<N>, host::Storage)>, Error> {
    let l = loader;
    let low = |l: &mut Loader<'_>| residual(l, Some(INJECT), Low::SIZE).map(gate);
    let mut children = Children::default();
    let input = children.ask(l.field(BEFORE_MIXER, low))?;
    let mixer = children.ask(delta(l))?;
    let post = children.ask(l.field(BEFORE_EXPERTS, low))?;
    let mlp = children.ask(experts(l))?;
    (children.node(input.zip(mixer).zip(post).zip(mlp))).map(layer)
}

fn attention_layers<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<AttnLayer<(Depth<N>, host::Storage)>, Error> {
    let l = loader;
    let low = |l: &mut Loader<'_>| residual(l, Some(INJECT), Low::SIZE).map(gate);
    let mut children = Children::default();
    let input = children.ask(l.field(BEFORE_MIXER, low))?;
    let mixer = children.ask(indexed(l))?;
    let post = children.ask(l.field(BEFORE_EXPERTS, low))?;
    let mlp = children.ask(experts(l))?;
    (children.node(input.zip(mixer).zip(post).zip(mlp))).map(layer)
}

/// The gain, the down and the up projection of a gate, stacked or alone.
type Gate<Norm, Down, Up> = (
    Source<f32, Chips, Norm>,
    Source<bf16, Chips, Down>,
    Source<bf16, Chips, Up>,
);

fn gate<L: AxisName, X: Memory>(
    (hc_norm, input_mix_weight_down, input_mix_weight_up): (
        X::Tensor<f32, Chips, hyper::Gain>,
        X::Tensor<bf16, Chips, hyper::Down<L>>,
        X::Tensor<bf16, Chips, hyper::Up<L>>,
    ),
) -> HyperConnection<L, X> {
    HyperConnection {
        hc_norm,
        input_mix_weight_down,
        input_mix_weight_up,
    }
}

/// A gate of the residual streams: the rows of `inject` lie behind those of the rank, and zeros fill
/// `low`.
fn residual<Norm: M + 'static, Down: M + 'static, Up: M + 'static>(
    loader: &mut Loader<'_>,
    inject: Option<&'static str>,
    low: usize,
) -> Result<Gate<Norm, Down, Up>, Error> {
    let l = loader;
    let mut children = Children::default();
    let scale = 1.0 / Stream::SIZE as f32;
    let hc_norm = children.ask(stream_gain(l, "hc_norm.weight", scale))?;
    let input_mix_weight_down = children.ask(l.leaf(|l| {
        let down = bf16s(l, "input_mix_weight_down.weight", &[Rank::SIZE, WIDE])?;
        let inject = (inject.map(|name| bf16s(l, name, &[Stream::SIZE, WIDE]))).transpose()?;
        Ok(Reader::new(move || {
            let mut rows = down.read()?;
            if let Some(inject) = &inject {
                rows.extend(inject.read()?);
            }
            Ok(by_block(&ordered(rows), low).repeat(CHIPS))
        }))
    }))?;
    let input_mix_weight_up = children.ask(l.leaf(|l| {
        let up = bf16s(l, "input_mix_weight_up.weight", &[WIDE, Rank::SIZE])?;
        Ok(up.map(move |whole| {
            let rows = fill([WIDE, low], |at, row| {
                let from = stream_feature(at) * Rank::SIZE;
                row[..Rank::SIZE].copy_from_slice(&whole[from..][..Rank::SIZE]);
            });
            rows.repeat(CHIPS)
        }))
    }))?;
    let node = hc_norm.zip(input_mix_weight_down).zip(input_mix_weight_up);
    let ((gain, down), up) = children.node(node)?;
    Ok((gain, down, up))
}

/// `[row, stream feature]` rows as `[feature block, low, feature]`, zeros past the last row.
fn by_block(rows: &[bf16], low: usize) -> Vec<bf16> {
    let block = Feature::SIZE;
    fill([WIDE / block * low, block], |at, run| {
        let from = at % low * WIDE + at / low * block;
        if let Some(features) = rows.get(from..from + block) {
            run.copy_from_slice(features);
        }
    })
}

/// One plus the checkpoint's gain of every stream, times `scale`.
fn stream_gain<E: M + 'static>(
    loader: &mut Loader<'_>,
    name: &str,
    scale: f32,
) -> Result<Source<f32, Chips, E>, Error> {
    let gains = move |gain| scaled(&ordered(gain), scale);
    whole(loader, name, &[WIDE], gains)
}

fn scaled(gain: &[f32], scale: f32) -> Vec<f32> {
    gain.iter().map(|gain| (1.0 + gain) * scale).collect()
}

fn lookup(loader: &mut Loader<'_>) -> Result<Lookup<host::Storage>, Error> {
    let l = loader;
    let mut children = Children::default();
    let proj = children.ask(key_value(l))?;
    let root = (HIDDEN as f32).sqrt().recip();
    let norm_key = children.ask(stream_gain(l, "norm_key.weight", root))?;
    let norm_query = children.ask(stream_gain(l, "norm_query.weight", 1.0))?;
    let norm_conv = children.ask(stream_gain(l, "norm_conv.weight", 1.0))?;
    let by_tap = |taps: Vec<f32>| -> Vec<f32> {
        (0..Tap::SIZE * WIDE)
            .map(|at| taps[stream_feature(at % WIDE) * Tap::SIZE + at / WIDE])
            .collect()
    };
    let conv1d = children.ask(whole(l, "conv1d.weight", &[WIDE, 1, Tap::SIZE], by_tap))?;
    let node = proj
        .zip(norm_key)
        .zip(norm_query)
        .zip(norm_conv)
        .zip(conv1d);
    let ((((proj, norm_key), norm_query), norm_conv), conv1d) = children.node(node)?;
    Ok(Lookup {
        proj,
        norm_key,
        norm_query,
        norm_conv,
        conv1d,
    })
}

/// The recurrent mixers.
fn delta<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<DeltaMixer<(Depth<N>, host::Storage)>, Error> {
    const QKV: Matrices = &[("linear_attn.in_proj_qkv.weight", CHIPS * Convolved::SIZE)];
    const GATE: Matrices = &[("linear_attn.in_proj_z.weight", CHIPS * OWN)];
    let l = loader;
    let heads = CHIPS * HEADS;
    let channels = CHIPS * (2 * KEYS + HEADS * Dv::SIZE);
    let mut children = Children::default();
    let qkv = children.ask(rows(l, QKV, Convolved::SIZE, |chip, output| {
        Some((0, channel(chip, output)))
    }))?;
    let z = children.ask(rows(l, GATE, OWN, |chip, output| {
        Some((0, chip * OWN + output))
    }))?;
    let out = children.ask(from_heads(l, "linear_attn.out_proj.weight", OWN))?;
    let projections = qkv.zip(z).zip(out);
    let strengths = children.ask(l.leaf(|l| {
        let a = bf16s(l, "linear_attn.in_proj_a.weight", &[heads, HIDDEN])?;
        let b = bf16s(l, "linear_attn.in_proj_b.weight", &[heads, HIDDEN])?;
        Ok(Reader::new(move || {
            let kinds = [ordered(a.read()?), ordered(b.read()?)];
            Ok(fill([CHIPS * Sums::SIZE, HIDDEN], |at, row| {
                let (chip, at) = (at / Sums::SIZE, at % Sums::SIZE);
                let (kind, head) = (at / HEAD_LANES, at % HEAD_LANES);
                if let Some(matrix) = kinds.get(kind).filter(|_| head < HEADS) {
                    let from = (chip * HEADS + head) * HIDDEN;
                    row.copy_from_slice(&matrix[from..][..HIDDEN]);
                }
            }))
        }))
    }))?;
    let decays = children.ask(l.leaf(|l| {
        let bias = l.field("linear_attn.dt_bias", |l| l.floats(&[heads]))?;
        let log = l.field("linear_attn.A_log", |l| l.floats(&[heads]))?;
        Ok(Reader::new(move || {
            let bias = bias.read()?;
            let rate: Vec<f32> = log.read()?.iter().map(|log| -log.exp()).collect();
            let mut constants = Vec::with_capacity(CHIPS * Kind::SIZE * HEAD_LANES);
            for (bias, rate) in bias.chunks(HEADS).zip(rate.chunks(HEADS)) {
                for own in [bias, rate] {
                    constants.extend_from_slice(own);
                    constants.resize(constants.len() + HEAD_LANES - HEADS, 0.0);
                }
            }
            Ok(constants)
        }))
    }))?;
    let taps = children.ask(l.leaf(|l| {
        let taps = bf16s(l, "linear_attn.conv1d.weight", &[channels, 1, Tap::SIZE])?;
        Ok(taps.map(|taps| {
            fill([CHIPS * Part::SIZE * Tap::SIZE, KEYS], |at, row| {
                let (chip, tap) = (at / (Part::SIZE * Tap::SIZE), at % Tap::SIZE);
                let part = at / Tap::SIZE % Part::SIZE;
                if part < 2 + Rep::SIZE {
                    let from = channel(chip, part * KEYS);
                    for (at, value) in row.iter_mut().enumerate() {
                        *value = taps[(from + at) * Tap::SIZE + tap];
                    }
                }
            })
        }))
    }))?;
    let norm = children.ask(whole(l, "linear_attn.norm.weight", &[Dv::SIZE], to_bf16))?;
    let recurrence = strengths.zip(decays).zip(taps).zip(norm);
    let (((in_proj_qkv, in_proj_z), out_proj), (((in_proj_ba, decay_consts), conv1d), norm)) =
        children.node(projections.zip(recurrence))?;
    Ok(Gdn {
        in_proj_qkv,
        in_proj_z,
        in_proj_ba,
        decay_consts,
        conv1d,
        norm,
        out_proj,
    })
}

/// Places of a chip's value heads in the leaves of its strengths.
const HEAD_LANES: usize = Gates::SIZE / 2;

/// The checkpoint's convolved channel of feature `at` of a chip's queries, keys, then values.
fn channel(chip: usize, at: usize) -> usize {
    match at / KEYS {
        group @ (0 | 1) => (group * CHIPS + chip) * KEYS + at % KEYS,
        _ => 2 * CHIPS * KEYS + chip * HEADS * Dv::SIZE + at - 2 * KEYS,
    }
}

/// A chip has six query heads in eight places, and the key head that its heads share with those
/// of one other chip.
fn indexed<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<Attention<(Depth<N>, host::Storage)>, Error> {
    const QG: Matrices = &[("self_attn.q_proj.weight", 2 * CHIPS * OWN)];
    const KV: Matrices = &[
        ("self_attn.k_proj.weight", 2 * HEAD),
        ("self_attn.v_proj.weight", 2 * HEAD),
        ("self_attn.indexer.index_qk_proj.weight", INDEX),
    ];
    let l = loader;
    let mut children = Children::default();
    let qg = children.ask(rows(l, QG, Pairs::SIZE, |chip, output| {
        let (gate, query) = (output / Values::SIZE, output % Values::SIZE);
        let head = (chip * OWN + query) / HEAD;
        (query < OWN).then_some((0, (2 * head + gate) * HEAD + query % HEAD))
    }))?;
    let kv = children.ask(rows(l, KV, Values::SIZE, |chip, output| {
        const INDEXED: usize = 2 * HEAD;
        match output {
            0..INDEXED => Some((output / HEAD, chip / 2 * HEAD + output % HEAD)),
            _ => (output - INDEXED < INDEX).then_some((2, output - INDEXED)),
        }
    }))?;
    let out = children.ask(from_heads(l, "self_attn.o_proj.weight", Values::SIZE))?;
    let projections = qg.zip(kv).zip(out);
    let root = (Head::SIZE as f32).sqrt().recip();
    let q = children.ask(gain(l, "self_attn.q_norm.weight", root))?;
    let k = children.ask(gain(l, "self_attn.k_norm.weight", 1.0))?;
    let index_q = children.ask(gain(l, "self_attn.indexer.q_layernorm.weight", 1.0))?;
    let index_k = children.ask(gain(l, "self_attn.indexer.k_layernorm.weight", 1.0))?;
    let norms = q.zip(k).zip(index_q.zip(index_k));
    let (((in_proj_qg, in_proj_kv), o_proj), ((q_norm, k_norm), (index_q_norm, index_k_norm))) =
        children.node(projections.zip(norms))?;
    Ok(Attention {
        in_proj_qg,
        in_proj_kv,
        q_norm,
        k_norm,
        index_q_norm,
        index_k_norm,
        o_proj,
    })
}

/// One plus the gain `name` of every attention layer, times `scale`.
fn gain<const N: usize, E: M + 'static>(
    loader: &mut Loader<'_>,
    name: &str,
    scale: f32,
) -> Result<Source<f32, Chips, m![{ Symbol<Depth<N>> }, { E }]>, Error> {
    whole(loader, name, &[E::SIZE], move |gain| scaled(&gain, scale))
}

/// The checkpoint's feature at place `at` of the residual streams.
fn stream_feature(at: usize) -> usize {
    at / HIDDEN * HIDDEN + feature(at % HIDDEN)
}

/// Rows of hidden features in the decoder's order.
fn ordered<D: Copy + Send + Sync>(rows: Vec<D>) -> Vec<D> {
    (0..rows.len())
        .into_par_iter()
        .map(|at| rows[stream_feature(at)])
        .collect()
}

/// `rows` rows of `width`, each what `write` makes of zeros.
fn fill([rows, width]: [usize; 2], write: impl Fn(usize, &mut [bf16]) + Sync) -> Vec<bf16> {
    let mut values = vec![bf16::from_bits(0); rows * width];
    (values.par_chunks_exact_mut(width).enumerate()).for_each(|(at, row)| write(at, row));
    values
}

/// The code that the checkpoint stores as `byte`.
fn code(byte: u8) -> f8e4m3 {
    <f8e4m3 as ScalarBytes>::from_le_bytes(&[byte])
}

/// BF16 matrices of hidden features by their names, and the rows of each.
type Matrices = &'static [(&'static str, usize)];

/// A chip's `outputs` rows of hidden features: `place` names the matrix and row of each, or none
/// for one of zeros.
fn rows<E: M + 'static>(
    loader: &mut Loader<'_>,
    matrices: Matrices,
    outputs: usize,
    place: impl Fn(usize, usize) -> Option<(usize, usize)> + Copy + Send + Sync + 'static,
) -> Result<Source<bf16, Chips, E>, Error> {
    loader.leaf(|l| {
        let matrices = (matrices.iter())
            .map(|&(name, rows)| Ok(bf16s(l, name, &[rows, HIDDEN])?.map(ordered)))
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Reader::new(move || {
            let matrices = (matrices.iter().map(Reader::read)).collect::<Result<Vec<_>, _>>()?;
            Ok(fill([CHIPS * outputs, HIDDEN], |at, row| {
                if let Some((matrix, output)) = place(at / outputs, at % outputs) {
                    row.copy_from_slice(&matrices[matrix][output * HIDDEN..][..HIDDEN]);
                }
            }))
        }))
    })
}

/// Every hidden feature from a chip's own heads, in `inputs` places.
fn from_heads<E: M + 'static>(
    loader: &mut Loader<'_>,
    name: &str,
    inputs: usize,
) -> Result<Source<bf16, Chips, E>, Error> {
    loader.leaf(|l| {
        let whole = bf16s(l, name, &[HIDDEN, CHIPS * OWN])?;
        Ok(whole.map(move |whole| columns(&whole, OWN, inputs)))
    })
}

/// The rows of a matrix onto the hidden features, a chip's `own` columns of each, padded to
/// `width`.
fn columns(whole: &[bf16], own: usize, width: usize) -> Vec<bf16> {
    fill([CHIPS * HIDDEN, width], |at, row| {
        let from = (feature(at % HIDDEN) * CHIPS + at / HIDDEN) * own;
        row[..own].copy_from_slice(&whole[from..][..own]);
    })
}

/// A chip's quarter of every stream's key, then of the value, from embeddings in their own
/// order.
fn key_value(
    loader: &mut Loader<'_>,
) -> Result<Source<bf16, Chips, m![{ Symbol<Side> }, { Symbol<Share> }, { Symbol<Hidden> }]>, Error>
{
    const { assert!(CHIPS * Share::SIZE == HIDDEN) };
    loader.leaf(|l| {
        let key = bf16s(l, "key_proj.weight", &[WIDE, HIDDEN])?;
        let value = bf16s(l, "value_proj.weight", &[HIDDEN, HIDDEN])?;
        Ok(Reader::new(move || {
            let whole = [key.read()?, value.read()?].concat();
            let sides = whole.len() / HIDDEN / HIDDEN;
            Ok(fill([CHIPS * sides * Share::SIZE, HIDDEN], |at, row| {
                let (chip, at) = (at / (sides * Share::SIZE), at % (sides * Share::SIZE));
                let (side, feature) = (at / Share::SIZE, chip * Share::SIZE + at % Share::SIZE);
                let from = stream_feature(side * HIDDEN + feature) * HIDDEN;
                row.copy_from_slice(&whole[from..][..HIDDEN]);
            }))
        }))
    })
}
