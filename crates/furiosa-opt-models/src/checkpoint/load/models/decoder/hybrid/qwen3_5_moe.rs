//! Loads a `Qwen3_5MoeForConditionalGeneration` FP8 checkpoint into the two-chip Qwen3.5-MoE
//! decoder.
//!
//! - Every leaf holds one weight on both chips, in the order the decoder's schedule reads.
//! - A chip holds half the heads and half of every expert's width; both hold every hidden feature.
//! - FP8 codes and their 128 x 128 block scales keep the checkpoint's values.
//! - The vision tower and the draft head are declared unused.

use super::{
    BLOCK, attention, bf16s, block_scaled, gains, head, head_bias, head_ranks, language, layer,
    recurrent, root, to_bf16, whole,
};
use crate::Error;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use crate::tensor::{Tensor, host};
use furiosa_opt_kernels::models::decoder::qwen3_5::{Dk, Dv, HybridLayers, Part, Tap};
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::{
    ATTN_LAYERS, Attention, AttnLayer, Catalog, Chips, Convolved, DELTA_LAYERS, DeltaLayer,
    DeltaMixer, Expert, Experts, ForCausalLM, Head, Hidden, Inter, KHead, Kind, KvHead, Norm,
    QHead, QueryGate, SparseMoe, Strengths, TwoChips, VHead, Values, Vocabulary, moe::Eight,
};
use furiosa_opt_kernels::modules::language::{Backbone, Embedding, Readout};
use furiosa_opt_kernels::modules::linear::Linear;
use furiosa_opt_kernels::modules::normalization::RmsNorm;
use furiosa_opt_kernels::tensor::quantization::{Quantization, Scaled};
use furiosa_opt_kernels::tensor::{Parameter, memory::Depth};
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;
use std::iter;
use std::marker::PhantomData;

const CHIPS: usize = Chips::SIZE;
const HIDDEN: usize = Hidden::SIZE;
const HEAD: usize = Head::SIZE;
const QUERIES: usize = QHead::SIZE * HEAD;
/// Query or key features of a chip's recurrent projection.
const DELTA_KEYS: usize = KHead::SIZE * Dk::SIZE;
/// Input blocks of the hidden features, of a chip's own value or query heads, and of its half of an
/// expert.
const WIDTH: usize = HIDDEN / BLOCK;
const HEADS_WIDTH: usize = Values::SIZE / BLOCK;
const LOCAL_WIDTH: usize = Inter::SIZE / BLOCK;

axes![Intermediate = 512];

/// The elements of [`Strengths`].
type GateCodes = m![Kind, Hidden / 128, VHead % 8, VHead / 8, Hidden % 128];

/// A projection of the decoder: the equally shaped block-scaled FP8 matrices it joins, and the
/// share of each a chip holds.
struct Projection {
    matrices: fn() -> Vec<String>,
    /// Outputs and inputs of a stored matrix.
    shape: [usize; 2],
    /// Outputs and input blocks of a matrix a chip holds.
    share: [usize; 2],
    /// Outputs under one stored scale.
    tile: usize,
    /// The chip's output and input block whose codes run `at` holds.
    run: fn(usize) -> (usize, usize),
    /// The matrix's row and input block of a chip's output and input block.
    place: fn(usize, usize, usize) -> (usize, usize),
}

impl Projection {
    const fn new<In: M, Out: M>(
        matrices: fn() -> Vec<String>,
        share: [usize; 2],
        run: fn(usize) -> (usize, usize),
        place: fn(usize, usize, usize) -> (usize, usize),
    ) -> Self {
        Self {
            matrices,
            shape: [Out::SIZE, In::SIZE],
            share,
            tile: BLOCK,
            run,
            place,
        }
    }

    fn load<C: M + 'static, S: M + 'static>(
        &'static self,
        loader: &mut Loader<'_>,
    ) -> Result<
        Scaled<Source<f8e4m3, Chips, C>, Source<f32, Chips, S>, { Quantization::FP8_BLOCK }>,
        Error,
    > {
        let (codes, scales) = loader.pair(|l| {
            let mut children = Children::default();
            let matrices = (self.matrices)()
                .iter()
                .map(|name| children.ask(block_scaled(l, name, self.shape)))
                .collect::<Result<Vec<_>, _>>()?;
            let matrices = children.node(matrices.into_iter().collect::<Option<Vec<_>>>())?;
            let (codes, scales): (Vec<_>, Vec<_>) = matrices.into_iter().unzip();
            Ok((
                Reader::new(move || Ok(self.codes(&codes))),
                Reader::new(move || self.scales(&scales)),
            ))
        })?;
        Ok(Scaled {
            codes,
            scales,
            extra: (),
        })
    }

    fn codes(&self, matrices: &[Tensor<host::Storage>]) -> Vec<f8e4m3> {
        let [outputs, blocks] = self.share;
        let share = outputs * blocks * BLOCK;
        let mut codes = vec![f8e4m3::from_f32(0.0); CHIPS * matrices.len() * share];
        (codes.par_chunks_mut(share).enumerate()).for_each(|(at, codes)| {
            let (chip, stored) = (at / matrices.len(), matrices[at % matrices.len()].bytes());
            for (at, run) in codes.chunks_exact_mut(BLOCK).enumerate() {
                let (output, block) = (self.run)(at);
                let (row, block) = (self.place)(chip, output, block);
                let from = row * self.shape[1] + block * BLOCK;
                for (code, &byte) in run.iter_mut().zip(&stored[from..from + BLOCK]) {
                    *code = <f8e4m3 as ScalarBytes>::from_le_bytes(&[byte]);
                }
            }
        });
        codes
    }

    fn scales(&self, grids: &[Reader<Vec<f32>>]) -> Result<Vec<f32>, Error> {
        let grids: Vec<Vec<f32>> = grids.iter().map(Reader::read).collect::<Result<_, _>>()?;
        let [outputs, blocks] = self.share;
        let tiles = outputs / self.tile * blocks;
        let mut scales = Vec::with_capacity(CHIPS * grids.len() * tiles * Eight::SIZE);
        for chip in 0..CHIPS {
            for grid in &grids {
                for tile in 0..tiles {
                    let output = tile / blocks * self.tile;
                    let (row, block) = (self.place)(chip, output, tile % blocks);
                    let scale = grid[row / BLOCK * (self.shape[1] / BLOCK) + block];
                    scales.extend([scale; Eight::SIZE]);
                }
            }
        }
        Ok(scales)
    }
}

static DELTA_QKV: Projection = Projection::new::<m![Hidden], m![TwoChips, Convolved]>(
    || vec!["linear_attn.in_proj_qkv".into()],
    [Convolved::SIZE, WIDTH],
    tiled::<BLOCK, WIDTH>,
    |chip, output, block| (convolved_row(chip, output), block),
);

static DELTA_GATE: Projection = Projection::new::<m![Hidden], m![TwoChips, Values]>(
    || vec!["linear_attn.in_proj_z".into()],
    [Values::SIZE, WIDTH],
    tiled::<BLOCK, WIDTH>,
    |chip, output, block| (chip * Values::SIZE + output, block),
);

/// Every hidden feature from a chip's own value heads.
static DELTA_OUT: Projection = Projection::new::<m![TwoChips, Values], m![Hidden]>(
    || vec!["linear_attn.out_proj".into()],
    [HIDDEN, HEADS_WIDTH],
    tiled::<BLOCK, HEADS_WIDTH>,
    |chip, output, block| (output, chip * HEADS_WIDTH + block),
);

/// Queries of a chip's heads, then their gates; the checkpoint interleaves a head's query and gate.
static QUERY_GATE: Projection = Projection::new::<m![Hidden], m![TwoChips, QueryGate]>(
    || vec!["self_attn.q_proj".into()],
    [QueryGate::SIZE, WIDTH],
    tiled::<BLOCK, WIDTH>,
    |chip, output, block| {
        let (gate, query) = (output / QUERIES, output % QUERIES);
        let head = chip * QHead::SIZE + query / HEAD;
        ((2 * head + gate) * HEAD + query % HEAD, block)
    },
);

static KEY_VALUE: Projection = Projection {
    tile: 16,
    ..Projection::new::<m![Hidden], m![TwoChips, KvHead, Head]>(
        || {
            ["self_attn.k_proj", "self_attn.v_proj"]
                .map(String::from)
                .into()
        },
        [KvHead::SIZE * HEAD, WIDTH],
        tiled::<16, WIDTH>,
        |chip, output, block| (chip * KvHead::SIZE * HEAD + output, block),
    )
};

/// Every hidden feature from a chip's own query heads.
static ATTENTION_OUT: Projection = Projection::new::<m![TwoChips, Values], m![Hidden]>(
    || vec!["self_attn.o_proj".into()],
    [HIDDEN, HEADS_WIDTH],
    tiled::<BLOCK, HEADS_WIDTH>,
    |chip, output, block| (output, chip * HEADS_WIDTH + block),
);

static EXPERT_GATE: Projection = expert_input(|| expert_names("gate_proj"));

static EXPERT_UP: Projection = expert_input(|| expert_names("up_proj"));

static EXPERT_DOWN: Projection = expert_output(|| expert_names("down_proj"));

static SHARED_GATE: Projection = shared_input(|| vec!["mlp.shared_expert.gate_proj".into()]);

static SHARED_UP: Projection = shared_input(|| vec!["mlp.shared_expert.up_proj".into()]);

static SHARED_DOWN: Projection = Projection::new::<m![Intermediate], m![Hidden]>(
    || vec!["mlp.shared_expert.down_proj".into()],
    [HIDDEN, LOCAL_WIDTH],
    tiled::<BLOCK, LOCAL_WIDTH>,
    |chip, output, block| (output, chip * LOCAL_WIDTH + block),
);

impl Load for ForCausalLM<Catalog<host::Storage>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        const TABLE: &[usize] = &[Vocabulary::SIZE, HIDDEN];
        root(loader, |l| {
            let model = language(l.checkpoint());
            let mut children = Children::default();
            let embedding = l.field(model, |l| whole(l, "embed_tokens.weight", TABLE, to_bf16));
            let embedding = children.ask(embedding)?;
            let delta = children.ask(recurrent(l, load_delta_layers::<DELTA_LAYERS>))?;
            let attention = children.ask(attention(l, load_attention_layers::<ATTN_LAYERS>))?;
            let norm = l.field(model, |l| whole(l, "norm.weight", &[HIDDEN], to_bf16));
            let norm = children.ask(norm)?;
            let head = children.ask(head(l, TABLE, to_bf16))?;
            let bias = children.ask(head_bias(l, Vocabulary::SIZE))?;
            let ranks = children.ask(head_ranks(l, Vocabulary::SIZE))?;

            let layers = delta.zip(attention);
            let readout = norm.zip(head).zip(bias.zip(ranks));
            let ((embedding, (recurrent, attention)), ((norm, head), (bias, ranks))) =
                children.node(embedding.zip(layers).zip(readout))?;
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
                        norm: RmsNorm::new(Parameter::new(norm)),
                    },
                    Readout(Linear { weight: head, bias }, ranks),
                ),
            })
        })
    }
}

/// Tiles of `TILE` outputs by one input block, `WIDTH` input blocks a row of tiles.
const fn tiled<const TILE: usize, const WIDTH: usize>(at: usize) -> (usize, usize) {
    (at / (TILE * WIDTH) * TILE + at % TILE, at / TILE % WIDTH)
}

/// The checkpoint row of a chip's convolved feature: queries, keys, then values of both chips.
fn convolved_row(chip: usize, feature: usize) -> usize {
    match feature / DELTA_KEYS {
        group @ (0 | 1) => (group * CHIPS + chip) * DELTA_KEYS + feature % DELTA_KEYS,
        _ => 2 * CHIPS * DELTA_KEYS + chip * Values::SIZE + feature - 2 * DELTA_KEYS,
    }
}

fn expert_names(projection: &str) -> Vec<String> {
    (0..Expert::SIZE)
        .map(|expert| format!("mlp.experts.{expert}.{projection}"))
        .collect()
}

/// A chip's half of an expert's width, row after row.
const fn expert_input(matrices: fn() -> Vec<String>) -> Projection {
    Projection::new::<m![Hidden], m![Intermediate]>(
        matrices,
        [Inter::SIZE, WIDTH],
        |at| (at / WIDTH, at % WIDTH),
        |chip, output, block| (chip * Inter::SIZE + output, block),
    )
}

/// Every hidden feature from a chip's half of an expert, in the order [`DownCodes`] names.
const fn expert_output(matrices: fn() -> Vec<String>) -> Projection {
    Projection::new::<m![Intermediate], m![Hidden]>(
        matrices,
        [HIDDEN, LOCAL_WIDTH],
        |at| {
            let (half, pair, quarter) = (at / 2048, at / 16 % 128, at / 4 % 4);
            (half * 1024 + quarter * 256 + pair * 2 + at % 2, at / 2 % 2)
        },
        |chip, output, block| (output, chip * LOCAL_WIDTH + block),
    )
}

const fn shared_input(matrices: fn() -> Vec<String>) -> Projection {
    Projection::new::<m![Hidden], m![Intermediate]>(
        matrices,
        [Inter::SIZE, WIDTH],
        tiled::<BLOCK, WIDTH>,
        |chip, output, block| (chip * Inter::SIZE + output, block),
    )
}

/// The projection of each value head's decay, then of its write strength, of a chip's own heads.
fn gate_codes(a: &[bf16], b: &[bf16]) -> Vec<bf16> {
    let mut codes = Vec::with_capacity(CHIPS * GateCodes::SIZE);
    for chip in 0..CHIPS {
        for matrix in [a, b] {
            for at in 0..VHead::SIZE * WIDTH {
                let (block, lane, half) = (at / VHead::SIZE, at / 2 % 8, at % 2);
                let from = (chip * VHead::SIZE + half * 8 + lane) * HIDDEN + block * BLOCK;
                codes.extend_from_slice(&matrix[from..from + BLOCK]);
            }
        }
    }
    codes
}

/// The time-step bias, then `-exp(A_log)` of a chip's own value heads.
fn decay_codes(bias: &[f32], log: &[f32]) -> Vec<f32> {
    let rate: Vec<f32> = log.iter().map(|log| -log.exp()).collect();
    (bias.chunks_exact(VHead::SIZE))
        .zip(rate.chunks_exact(VHead::SIZE))
        .flat_map(|(bias, rate)| bias.iter().chain(rate))
        .copied()
        .collect()
}

/// A chip's depthwise taps: its queries, keys and values, and zeros for the part that it lacks.
fn conv_codes(taps: &[bf16]) -> Vec<bf16> {
    let part = Tap::SIZE * DELTA_KEYS;
    let held = Convolved::SIZE / DELTA_KEYS;
    let mut codes = Vec::with_capacity(CHIPS * Part::SIZE * part);
    for chip in 0..CHIPS {
        for at in 0..held * part {
            let (group, tap, column) = (at / part, at / DELTA_KEYS % Tap::SIZE, at % DELTA_KEYS);
            let row = convolved_row(chip, group * DELTA_KEYS + column);
            codes.push(taps[row * Tap::SIZE + tap]);
        }
        codes.extend(iter::repeat_n(
            bf16::from_bits(0),
            (Part::SIZE - held) * part,
        ));
    }
    codes
}

fn load_delta_layers<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<DeltaLayer<(Depth<N>, host::Storage)>, Error> {
    let mut children = Children::default();
    let input = children.ask(load_norm(loader, "input_layernorm.weight"))?;
    let mixer = children.ask(load_mixer(loader))?;
    let post = children.ask(load_norm(loader, "post_attention_layernorm.weight"))?;
    let mlp = children.ask(load_moe(loader))?;
    (children.node(input.zip(mixer).zip(post).zip(mlp))).map(layer)
}

fn load_attention_layers<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<AttnLayer<(Depth<N>, host::Storage)>, Error> {
    let mut children = Children::default();
    let input = children.ask(load_norm(loader, "input_layernorm.weight"))?;
    let mixer = children.ask(load_attention(loader))?;
    let post = children.ask(load_norm(loader, "post_attention_layernorm.weight"))?;
    let mlp = children.ask(load_moe(loader))?;
    (children.node(input.zip(mixer).zip(post).zip(mlp))).map(layer)
}

/// A norm that the decoder reads as the checkpoint stores it: the offsets of its gains from one.
fn load_norm<const N: usize>(
    loader: &mut Loader<'_>,
    name: &str,
) -> Result<Norm<Hidden, (Depth<N>, host::Storage)>, Error> {
    whole(loader, name, &[HIDDEN], to_bf16).map(|weight| RmsNorm::new(Parameter::new(weight)))
}

fn load_moe<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<SparseMoe<(Depth<N>, host::Storage)>, Error> {
    let l = loader;
    let mut children = Children::default();
    let router = children.ask(whole(
        l,
        "mlp.gate.weight",
        &[Expert::SIZE, HIDDEN],
        to_bf16,
    ))?;
    let gate = children.ask(EXPERT_GATE.load(l))?;
    let up = children.ask(EXPERT_UP.load(l))?;
    let down = children.ask(EXPERT_DOWN.load(l))?;
    let shared_gate = children.ask(SHARED_GATE.load(l))?;
    let shared_up = children.ask(SHARED_UP.load(l))?;
    let shared_down = children.ask(SHARED_DOWN.load(l))?;
    let mix = whole(l, "mlp.shared_expert_gate.weight", &[1, HIDDEN], to_bf16);
    let mix = children.ask(mix)?;
    let experts = router.zip(gate).zip(up).zip(down);
    let shared = shared_gate.zip(shared_up).zip(shared_down);
    let ((((router, gate), up), down), (((shared_gate, shared_up), shared_down), mix)) =
        children.node(experts.zip(shared.zip(mix)))?;
    Ok(SparseMoe {
        experts: Experts {
            router,
            gate_proj: gate.codes,
            gate_scale: gate.scales,
            up_proj: up.codes,
            up_scale: up.scales,
            down_proj: down.codes,
            down_scale: down.scales,
        },
        shared_gate_proj: shared_gate.codes,
        shared_gate_scale: shared_gate.scales,
        shared_up_proj: shared_up.codes,
        shared_up_scale: shared_up.scales,
        shared_down_proj: shared_down.codes,
        shared_down_scale: shared_down.scales,
        shared_expert_gate: mix,
    })
}

fn load_mixer<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<DeltaMixer<(Depth<N>, host::Storage)>, Error> {
    const HEADS: usize = CHIPS * VHead::SIZE;
    let l = loader;
    let mut children = Children::default();
    let in_proj_qkv = children.ask(DELTA_QKV.load(l))?;
    let in_proj_z = children.ask(DELTA_GATE.load(l))?;
    let in_proj_ba = children.ask(l.leaf(|l| {
        let a = bf16s(l, "linear_attn.in_proj_a.weight", &[HEADS, HIDDEN])?;
        let b = bf16s(l, "linear_attn.in_proj_b.weight", &[HEADS, HIDDEN])?;
        Ok(Reader::new(move || Ok(gate_codes(&a.read()?, &b.read()?))))
    }))?;
    let decay_consts = children.ask(l.leaf(|l| {
        let bias = l.field("linear_attn.dt_bias", |l| l.floats(&[HEADS]))?;
        let log = l.field("linear_attn.A_log", |l| l.floats(&[HEADS]))?;
        Ok(Reader::new(move || {
            Ok(decay_codes(&bias.read()?, &log.read()?))
        }))
    }))?;
    let conv1d = children.ask(l.leaf(|l| {
        let shape = [CHIPS * Convolved::SIZE, 1, Tap::SIZE];
        Ok(bf16s(l, "linear_attn.conv1d.weight", &shape)?.map(|taps| conv_codes(&taps)))
    }))?;
    let norm = children.ask(whole(l, "linear_attn.norm.weight", &[Dv::SIZE], to_bf16))?;
    let out_proj = children.ask(DELTA_OUT.load(l))?;
    let projections = in_proj_qkv.zip(in_proj_z).zip(out_proj);
    let recurrence = in_proj_ba.zip(decay_consts).zip(conv1d).zip(norm);
    let (((in_proj_qkv, in_proj_z), out_proj), (((in_proj_ba, decay_consts), conv1d), norm)) =
        children.node(projections.zip(recurrence))?;
    Ok(DeltaMixer {
        in_proj_qkv,
        in_proj_z,
        in_proj_ba: Strengths(in_proj_ba),
        decay_consts,
        conv1d,
        norm,
        out_proj,
    })
}

fn load_attention<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<Attention<(Depth<N>, host::Storage)>, Error> {
    let l = loader;
    let mut children = Children::default();
    let q_gate_proj = children.ask(QUERY_GATE.load(l))?;
    let kv_proj = children.ask(KEY_VALUE.load(l))?;
    let q_norm = children.ask(whole(l, "self_attn.q_norm.weight", &[HEAD], gains))?;
    let k_norm = children.ask(whole(l, "self_attn.k_norm.weight", &[HEAD], gains))?;
    let o_proj = children.ask(ATTENTION_OUT.load(l))?;
    let projections = q_gate_proj.zip(kv_proj).zip(o_proj);
    let (((q_gate_proj, kv_proj), o_proj), (q_norm, k_norm)) =
        children.node(projections.zip(q_norm.zip(k_norm)))?;
    Ok(Attention {
        q_gate_proj,
        kv_proj,
        q_norm,
        k_norm,
        o_proj,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::TensorView;
    use furiosa_opt_kernels::models::decoder::qwen3_5_moe::KeyValues;
    use furiosa_opt_kernels::models::decoder::qwen3_5_moe::moe::{
        blocks::{DownCodes, WideCodes},
        shared::{DownBlocks, WideBlocks},
    };

    /// Codes of a projection in blocks, then of one in tiles.
    type BlockCodes<O, I> = m![O / 128, I / 128, O % 128, I % 128];
    type TileCodes<O, I> = m![O / 16, I / 128, O % 16, I % 128];

    /// Scrambled codes, so that two rows or two columns never hold the same run.
    fn scrambled(len: usize) -> Vec<i8> {
        (0..len as u32)
            .map(|at| {
                (at.wrapping_mul(0x9E37_79B1)
                    .rotate_left(11)
                    .wrapping_mul(0x85EB_CA77)
                    >> 24) as i8
            })
            .collect()
    }

    /// A chip's runs of `[Outputs, Inputs]` matrices follow the layout the schedule's type names.
    fn stores_as<Matrices: M + 'static, Stored: M + 'static>(projection: &Projection) {
        let [outputs, blocks] = projection.share;
        let matrices = scrambled(Matrices::SIZE);
        let runs: Vec<i8> = (matrices.chunks_exact(outputs * blocks * BLOCK))
            .flat_map(|matrix| {
                (0..outputs * blocks).flat_map(|at| {
                    let (output, block) = (projection.run)(at);
                    &matrix[(output * blocks + block) * BLOCK..][..BLOCK]
                })
            })
            .copied()
            .collect();
        let host: HostTensor<i8, Matrices> = HostTensor::from_vec(matrices);
        let want = TensorView::lay_out(host, &Stored::to_value());
        assert!(i8::to_buf(&runs)[..] == want[..]);
    }

    #[test]
    fn stores_every_projection_in_its_type_order() {
        stores_as::<m![Convolved, Hidden], BlockCodes<Convolved, Hidden>>(&DELTA_QKV);
        stores_as::<m![Values, Hidden], BlockCodes<Values, Hidden>>(&DELTA_GATE);
        stores_as::<m![Hidden, Values], BlockCodes<Hidden, Values>>(&DELTA_OUT);
        stores_as::<m![QueryGate, Hidden], BlockCodes<QueryGate, Hidden>>(&QUERY_GATE);
        stores_as::<m![KeyValues, Hidden], TileCodes<KeyValues, Hidden>>(&KEY_VALUE);
        stores_as::<m![Hidden, Values], BlockCodes<Hidden, Values>>(&ATTENTION_OUT);
        stores_as::<m![Inter, Hidden], WideBlocks>(&SHARED_GATE);
        stores_as::<m![Inter, Hidden], WideBlocks>(&SHARED_UP);
        stores_as::<m![Hidden, Inter], DownBlocks>(&SHARED_DOWN);
        stores_as::<m![Expert, Inter, Hidden], m![Expert, { WideCodes }]>(&EXPERT_GATE);
        stores_as::<m![Expert, Inter, Hidden], m![Expert, { WideCodes }]>(&EXPERT_UP);
        stores_as::<m![Expert, Hidden, Inter], m![Expert, { DownCodes }]>(&EXPERT_DOWN);
    }
}
