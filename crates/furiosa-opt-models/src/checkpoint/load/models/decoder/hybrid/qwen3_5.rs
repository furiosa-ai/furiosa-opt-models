//! Loads a `Qwen3_5ForConditionalGeneration` FP8 checkpoint into the two-chip Qwen3.5 decoder.

use super::{
    attention, bf16s, gains, head, head_bias, head_ranks, language, layer, recurrent, root,
    to_bf16, whole,
};
use crate::Error;
use crate::checkpoint::load::quantization::fp8;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use crate::tensor::host;
use furiosa_opt_kernels::models::decoder::qwen3_5::{
    ATTN_LAYERS, AttnLayer, BaCodes, Catalog, Chips, DELTA_LAYERS, DecayCodes, DeltaLayer,
    DeltaMixer, Dk, Dv, Expand, Ffn, ForCausalLM, Head, Hidden, HybridLayers, Inner, KHead, KvHead,
    Mixed, Mixer, Norm, Output, Part, Pass, QHead, Qgkv, Qkvz, Reduce, Tap, VHead, Vocabulary,
};
use furiosa_opt_kernels::modules::activation::Silu;
use furiosa_opt_kernels::modules::attention::Attention;
use furiosa_opt_kernels::modules::elementwise::Multiply;
use furiosa_opt_kernels::modules::feedforward::Mlp;
use furiosa_opt_kernels::modules::language::{Backbone, Embedding, Readout};
use furiosa_opt_kernels::modules::linear::Linear;
use furiosa_opt_kernels::modules::normalization::RmsNorm;
use furiosa_opt_kernels::modules::rotary::Rotary;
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
const KEYS: usize = KvHead::SIZE * HEAD;
const DELTA_KEYS: usize = KHead::SIZE * Dk::SIZE;
const VALUES: usize = VHead::SIZE * Dv::SIZE;
const CONVOLVED: usize = Part::SIZE * DELTA_KEYS;
const VALUE_HEADS: usize = CHIPS * VHead::SIZE;

axes![Two = 2, Convolved = 5120, FullIntermediate = 17408,];

/// How the decoder cuts a chip's `[outputs, inputs]` matrix: blocks of 32 outputs by `chunk`
/// inputs, a block's packets `packet` outputs by `lane` inputs.
#[derive(Clone, Copy)]
struct Packing {
    outputs: usize,
    inputs: usize,
    chunk: usize,
    packet: usize,
    lane: usize,
}

impl Packing {
    const BLOCK: usize = 32;

    /// Packs the matrix whose output `o` is the slice `row(o)`.
    fn pack<'a>(self, row: impl Fn(usize) -> &'a [f8e4m3] + Sync) -> Vec<f8e4m3> {
        let mut packed = vec![f8e4m3::from_f32(0.0); self.outputs * self.inputs];
        packed
            .par_chunks_mut(Self::BLOCK * self.inputs)
            .enumerate()
            .for_each(|(block, packed)| {
                let mut lanes = packed.chunks_exact_mut(self.lane);
                for chunk in (0..self.inputs).step_by(self.chunk) {
                    for packet in (0..Self::BLOCK).step_by(self.packet) {
                        for lane in (chunk..chunk + self.chunk).step_by(self.lane) {
                            for output in packet..packet + self.packet {
                                let row = row(block * Self::BLOCK + output);
                                lanes
                                    .next()
                                    .expect("the packing covers the block")
                                    .copy_from_slice(&row[lane..lane + self.lane]);
                            }
                        }
                    }
                }
            });
        packed
    }
}

/// A projection of the decoder: the block-scaled checkpoint matrices it joins, each under a scale for
/// every row, and how a chip reads them.
struct Projection {
    matrices: &'static [(
        &'static str,
        fn(&mut Loader<'_>) -> Result<(Reader<Vec<f8e4m3>>, Reader<Vec<f32>>), Error>,
    )],
    /// Inputs of a matrix.
    width: usize,
    packing: Packing,
    /// The matrix, its row and its first input that an output of a chip comes from.
    place: fn(usize, usize) -> (usize, usize, usize),
}

impl Projection {
    fn load<C: M + 'static, S: M + 'static>(
        &'static self,
        loader: &mut Loader<'_>,
    ) -> Result<
        Scaled<Source<f8e4m3, Chips, C>, Source<f32, Chips, S>, { Quantization::Fp8Channel }>,
        Error,
    > {
        let (codes, scales) = loader.pair(|l| {
            let mut children = Children::default();
            let matrices = (self.matrices.iter())
                .map(|&(name, folded)| children.ask(l.field(name, folded)))
                .collect::<Result<Vec<_>, _>>()?;
            let matrices = children.node(matrices.into_iter().collect::<Option<Vec<_>>>())?;
            let (codes, scales): (Vec<_>, Vec<_>) = matrices.into_iter().unzip();
            Ok((
                Reader::new(move || self.codes(&codes)),
                Reader::new(move || self.scales(&scales)),
            ))
        })?;
        Ok(Scaled {
            codes,
            scales,
            extra: (),
        })
    }

    fn codes(&self, matrices: &[Reader<Vec<f8e4m3>>]) -> Result<Vec<f8e4m3>, Error> {
        let matrices: Vec<Vec<f8e4m3>> = (matrices.par_iter())
            .map(Reader::read)
            .collect::<Result<_, _>>()?;
        let chips = (0..CHIPS).flat_map(|chip| {
            self.packing.pack(|output| {
                let (matrix, row, input) = (self.place)(chip, output);
                let from = row * self.width + input;
                &matrices[matrix][from..from + self.packing.inputs]
            })
        });
        Ok(chips.collect())
    }

    fn scales(&self, matrices: &[Reader<Vec<f32>>]) -> Result<Vec<f32>, Error> {
        let matrices: Vec<Vec<f32>> = (matrices.iter())
            .map(Reader::read)
            .collect::<Result<_, _>>()?;
        let chips = (0..CHIPS).flat_map(|chip| {
            let matrices = &matrices;
            (0..self.packing.outputs).map(move |output| {
                let (matrix, row, _) = (self.place)(chip, output);
                matrices[matrix][row]
            })
        });
        Ok(chips.collect())
    }
}

static QKVZ: Projection = Projection {
    matrices: &[
        (
            "linear_attn.in_proj_qkv.weight",
            fp8::folded::<m![Hidden], m![Two, Convolved]>,
        ),
        (
            "linear_attn.in_proj_z.weight",
            fp8::folded::<m![Hidden], m![Two, Mixed]>,
        ),
    ],
    width: HIDDEN,
    packing: Packing {
        outputs: <Qkvz as Pass>::Passes::SIZE * <Qkvz as Pass>::Out::SIZE,
        inputs: HIDDEN,
        chunk: <Qkvz as Pass>::InPart::SIZE,
        packet: <Qkvz as Pass>::OutPacket::SIZE,
        lane: <Qkvz as Pass>::InPacket::SIZE,
    },
    place: |chip, output| match output.checked_sub(CONVOLVED) {
        None => (0, convolved_row(chip, output), 0),
        Some(gate) => (1, chip * VALUES + gate, 0),
    },
};

static QGKV: Projection = Projection {
    matrices: &[
        (
            "self_attn.q_proj.weight",
            fp8::folded::<m![Hidden], m![Two, Two, Mixed]>,
        ),
        (
            "self_attn.k_proj.weight",
            fp8::folded::<m![Hidden], m![Two, KvHead, Head]>,
        ),
        (
            "self_attn.v_proj.weight",
            fp8::folded::<m![Hidden], m![Two, KvHead, Head]>,
        ),
    ],
    width: HIDDEN,
    packing: Packing {
        outputs: <Qgkv as Pass>::Passes::SIZE * <Qgkv as Pass>::Out::SIZE,
        inputs: HIDDEN,
        chunk: <Qgkv as Pass>::InPart::SIZE,
        packet: <Qgkv as Pass>::OutPacket::SIZE,
        lane: <Qgkv as Pass>::InPacket::SIZE,
    },
    place: |chip, output| match output.checked_sub(2 * QUERIES) {
        None => {
            let (gate, row) = (output / QUERIES, output % QUERIES);
            let head = chip * QHead::SIZE + row / HEAD;
            (0, (2 * head + gate) * HEAD + row % HEAD, 0)
        }
        Some(row) => (1 + row / KEYS, chip * KEYS + row % KEYS, 0),
    },
};

const OUT_PACKING: Packing = Packing {
    outputs: HIDDEN,
    inputs: Mixed::SIZE,
    chunk: <Output as Pass>::InPart::SIZE,
    packet: <Output as Pass>::OutPacket::SIZE,
    lane: <Output as Pass>::InPacket::SIZE,
};

static DELTA_OUT: Projection = Projection {
    matrices: &[(
        "linear_attn.out_proj.weight",
        fp8::folded::<m![Two, Mixed], m![Hidden]>,
    )],
    width: CHIPS * VALUES,
    packing: OUT_PACKING,
    place: |chip, output| (0, output, chip * VALUES),
};

static ATTENTION_OUT: Projection = Projection {
    matrices: &[(
        "self_attn.o_proj.weight",
        fp8::folded::<m![Two, Mixed], m![Hidden]>,
    )],
    width: CHIPS * QUERIES,
    packing: OUT_PACKING,
    place: |chip, output| (0, output, chip * QUERIES),
};

static GATE_UP: Projection = Projection {
    matrices: &[
        (
            "mlp.gate_proj.weight",
            fp8::folded::<m![Hidden], m![FullIntermediate]>,
        ),
        (
            "mlp.up_proj.weight",
            fp8::folded::<m![Hidden], m![FullIntermediate]>,
        ),
    ],
    width: HIDDEN,
    packing: Packing {
        outputs: <Expand as Pass>::Passes::SIZE * <Expand as Pass>::Out::SIZE,
        inputs: HIDDEN,
        chunk: <Expand as Pass>::InPart::SIZE,
        packet: <Expand as Pass>::OutPacket::SIZE,
        lane: <Expand as Pass>::InPacket::SIZE,
    },
    place: |chip, output| {
        let width = Inner::SIZE;
        (output / width, chip * width + output % width, 0)
    },
};

static DOWN: Projection = Projection {
    matrices: &[(
        "mlp.down_proj.weight",
        fp8::folded::<m![FullIntermediate], m![Hidden]>,
    )],
    width: CHIPS * Inner::SIZE,
    packing: Packing {
        outputs: HIDDEN,
        inputs: Inner::SIZE,
        chunk: <Reduce as Pass>::InPart::SIZE,
        packet: <Reduce as Pass>::OutPacket::SIZE,
        lane: <Reduce as Pass>::InPacket::SIZE,
    },
    place: |chip, output| (0, output, chip * Inner::SIZE),
};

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

fn convolved_row(chip: usize, feature: usize) -> usize {
    match feature / DELTA_KEYS {
        group @ (0 | 1) => (group * CHIPS + chip) * DELTA_KEYS + feature % DELTA_KEYS,
        _ => 2 * CHIPS * DELTA_KEYS + chip * VALUES + feature - 2 * DELTA_KEYS,
    }
}

fn gate_codes(a: &[bf16], b: &[bf16]) -> Vec<bf16> {
    const LANES: usize = 8;
    const PART: usize = HIDDEN / LANES;
    let mut codes = Vec::with_capacity(CHIPS * <BaCodes as M>::SIZE);
    for owner in [0, 1, 1, 0] {
        for matrix in [a, b] {
            for lane in 0..LANES {
                for part in 0..HIDDEN / PART {
                    for group in 0..VHead::SIZE / LANES {
                        let head = owner * VHead::SIZE + group * LANES + lane;
                        let from = head * HIDDEN + part * PART;
                        codes.extend_from_slice(&matrix[from..from + PART]);
                    }
                }
            }
        }
    }
    codes
}

fn decay_codes(bias: &[f32], log: &[f32]) -> Vec<f32> {
    let rate: Vec<f32> = log.iter().map(|log| -log.exp()).collect();
    let lanes = <DecayCodes as M>::SIZE / (2 * CHIPS);
    [0, 1, 1, 0]
        .into_iter()
        .flat_map(|owner| {
            [bias, &rate].into_iter().flat_map(move |values| {
                let own = &values[owner * VHead::SIZE..][..VHead::SIZE];
                own.iter()
                    .copied()
                    .chain(iter::repeat_n(0.0, lanes - VHead::SIZE))
            })
        })
        .collect()
}

fn conv_codes(taps: &[bf16]) -> Vec<bf16> {
    let groups = CONVOLVED / DELTA_KEYS;
    let mut codes = Vec::with_capacity(CHIPS * Part::SIZE * Tap::SIZE * DELTA_KEYS);
    for chip in 0..CHIPS {
        for group in 0..groups {
            for tap in 0..Tap::SIZE {
                codes.extend((0..DELTA_KEYS).map(|feature| {
                    let row = convolved_row(chip, group * DELTA_KEYS + feature);
                    taps[row * Tap::SIZE + tap]
                }));
            }
        }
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
    let mlp = children.ask(load_ffn(loader))?;
    (children.node(input.zip(mixer).zip(post).zip(mlp))).map(layer)
}

fn load_attention_layers<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<AttnLayer<(Depth<N>, host::Storage)>, Error> {
    let mut children = Children::default();
    let input = children.ask(load_norm(loader, "input_layernorm.weight"))?;
    let mixer = children.ask(load_attention(loader))?;
    let post = children.ask(load_norm(loader, "post_attention_layernorm.weight"))?;
    let mlp = children.ask(load_ffn(loader))?;
    (children.node(input.zip(mixer).zip(post).zip(mlp))).map(layer)
}

/// A norm that the decoder reads as the checkpoint stores it: the offsets of its gains from one.
fn load_norm<const N: usize>(
    loader: &mut Loader<'_>,
    name: &str,
) -> Result<Norm<Hidden, (Depth<N>, host::Storage)>, Error> {
    whole(loader, name, &[HIDDEN], to_bf16).map(|weight| RmsNorm::new(Parameter::new(weight)))
}

fn load_head_norm<const N: usize>(
    loader: &mut Loader<'_>,
    name: &str,
) -> Result<Norm<Head, (Depth<N>, host::Storage), f32>, Error> {
    whole(loader, name, &[HEAD], gains).map(|weight| RmsNorm::new(Parameter::new(weight)))
}

fn load_ffn<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<Ffn<(Depth<N>, host::Storage)>, Error> {
    let mut children = Children::default();
    let gate = children.ask(GATE_UP.load(loader))?;
    let down = children.ask(DOWN.load(loader))?;
    children
        .node(gate.zip(down))
        .map(|(gate_proj, down_proj)| Mlp {
            gate_proj,
            fc1: (),
            activation: Silu,
            multiply: Multiply,
            fc2: down_proj,
        })
}

fn load_mixer<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<DeltaMixer<(Depth<N>, host::Storage)>, Error> {
    let l = loader;
    let mut children = Children::default();
    let in_proj_qkvz = children.ask(QKVZ.load(l))?;
    let in_proj_ba = children.ask(l.leaf(|l| {
        let a = bf16s(l, "linear_attn.in_proj_a.weight", &[VALUE_HEADS, HIDDEN])?;
        let b = bf16s(l, "linear_attn.in_proj_b.weight", &[VALUE_HEADS, HIDDEN])?;
        Ok(Reader::new(move || Ok(gate_codes(&a.read()?, &b.read()?))))
    }))?;
    let decay_consts = children.ask(l.leaf(|l| {
        let bias = l.field("linear_attn.dt_bias", |l| l.floats(&[VALUE_HEADS]))?;
        let log = l.field("linear_attn.A_log", |l| l.floats(&[VALUE_HEADS]))?;
        Ok(Reader::new(move || {
            Ok(decay_codes(&bias.read()?, &log.read()?))
        }))
    }))?;
    let conv1d = children.ask(l.leaf(|l| {
        let shape = [CHIPS * CONVOLVED, 1, Tap::SIZE];
        Ok(bf16s(l, "linear_attn.conv1d.weight", &shape)?.map(|taps| conv_codes(&taps)))
    }))?;
    let norm = children.ask(whole(l, "linear_attn.norm.weight", &[Dv::SIZE], to_bf16))?;
    let out_proj = children.ask(DELTA_OUT.load(l))?;
    let projections = in_proj_qkvz.zip(out_proj);
    let recurrence = in_proj_ba.zip(decay_consts).zip(conv1d).zip(norm);
    let ((in_proj_qkvz, out_proj), (((in_proj_ba, decay_consts), conv1d), norm)) =
        children.node(projections.zip(recurrence))?;
    Ok(DeltaMixer {
        in_proj_qkvz,
        in_proj_ba,
        decay_consts,
        conv1d,
        norm,
        out_proj,
    })
}

fn load_attention<const N: usize>(
    loader: &mut Loader<'_>,
) -> Result<Mixer<(Depth<N>, host::Storage)>, Error> {
    let mut children = Children::default();
    let projection = children.ask(QGKV.load(loader))?;
    let query_norm = children.ask(load_head_norm(loader, "self_attn.q_norm.weight"))?;
    let key_norm = children.ask(load_head_norm(loader, "self_attn.k_norm.weight"))?;
    let output = children.ask(ATTENTION_OUT.load(loader))?;
    children
        .node(projection.zip(query_norm).zip(key_norm).zip(output))
        .map(|(((qkv, q_norm), k_norm), o_proj)| Attention {
            qkv,
            q_norm,
            k_norm,
            positions: Rotary::new(),
            cache: (),
            attend: Default::default(),
            o_proj,
        })
}

#[cfg(test)]
mod tests {
    use super::super::tests::{published, read};
    use super::*;
    use crate::checkpoint::TensorView;
    use furiosa_opt_kernels::models::decoder::qwen3_5::{Channels, Packed};

    fn packs_as<P: Pass>(packing: Packing) {
        type Rows<P> = Pair<
            Symbol<<P as Pass>::Passes>,
            Pair<Symbol<<P as Pass>::Out>, Symbol<<P as Pass>::In>>,
        >;
        let matrix: Vec<f8e4m3> = (0..Rows::<P>::SIZE)
            .map(|at| f8e4m3::from_f32((at % 113) as f32 / 8.0))
            .collect();
        let packed = packing.pack(|output| &matrix[output * packing.inputs..][..packing.inputs]);
        let host: HostTensor<f8e4m3, Rows<P>> = HostTensor::from_vec(matrix);
        let want = TensorView::lay_out(host, &Packed::<P>::to_value());
        assert!(f8e4m3::to_buf(&packed)[..] == want[..]);
    }

    /// Packed byte order for every projection matches its `Packed<P>` mapping type.
    #[test]
    fn packs_every_projection_in_its_type_order() {
        packs_as::<Qkvz>(QKVZ.packing);
        packs_as::<Qgkv>(QGKV.packing);
        packs_as::<Output>(OUT_PACKING);
        packs_as::<Expand>(GATE_UP.packing);
        packs_as::<Reduce>(DOWN.packing);
    }

    /// Layer `at` of a stacked projection, its codes under their scales in the order of its rows.
    fn weights<P: Pass, const N: usize>(
        codes: &Source<f8e4m3, Chips, m![{ Symbol<Depth<N>> }, { Packed<P> }]>,
        scales: &Source<f32, Chips, m![{ Symbol<Depth<N>> }, { Channels<P> }]>,
        at: usize,
    ) -> Vec<f32> {
        type Rows<P> = Pair<
            Symbol<<P as Pass>::Passes>,
            Pair<Symbol<<P as Pass>::Out>, Symbol<<P as Pass>::In>>,
        >;
        let codes = read(codes, at);
        let scales = read(scales, at);
        let host: HostTensor<f8e4m3, m![{ Chips }, { Packed<P> }]> =
            HostTensor::try_from(codes).unwrap();
        let rows = TensorView::lay_out(host, &<m![{ Chips }, { Rows<P> }]>::to_value());
        let rows: HostTensor<f8e4m3, m![{ Chips }, { Rows<P> }]> =
            HostTensor::try_from(rows).unwrap();
        let scales: HostTensor<f32, m![{ Chips }, { Channels<P> }]> =
            HostTensor::try_from(scales).unwrap();
        let inputs = <P as Pass>::In::SIZE;
        (rows.into_vec().chunks_exact(inputs).zip(scales.into_vec()))
            .flat_map(|(row, scale)| row.iter().map(move |code| code.to_f32() * scale))
            .collect()
    }

    /// Strict load consumes every tensor of the published FP8 checkpoint and splits chips
    /// accurately.
    #[test]
    fn loads_the_published_checkpoint() {
        let Some(checkpoint) = published(
            "Qwen/Qwen3.8-27B-FP8",
            "c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
        ) else {
            return;
        };
        let source = &checkpoint;
        let model = Loader::new(source)
            .load_at::<ForCausalLM<Catalog<host::Storage>>>("")
            .unwrap();
        let layers = &model.model.0.layers;
        let stored = |name: &str, [rows, inputs]: [usize; 2]| -> Vec<f32> {
            let weight = format!("{name}.weight");
            let scale = format!("{name}.weight_scale_inv");
            let view = source.tensors[&weight].view();
            let grid = source.tensors[&scale].view();
            let grid = grid.floats().unwrap();
            assert_eq!(view.shape(), [rows, inputs]);
            (view.data().iter().enumerate())
                .map(|(at, &code)| {
                    let block = at / inputs / 128 * (inputs / 128) + at % inputs / 128;
                    <f8e4m3 as ScalarBytes>::from_le_bytes(&[code]).to_f32() * grid[block]
                })
                .collect()
        };
        let same = |got: &[f32], want: &[f32], what: &str| {
            let largest = want.iter().fold(0.0f32, |most, x| most.max(x.abs()));
            for (at, (got, want)) in got.iter().zip(want).enumerate() {
                let bound = want.abs() / 16.0 + largest / 16384.0 + 1e-5;
                assert!(
                    (got - want).abs() <= bound,
                    "{what} {at}: {got} against {want}"
                );
            }
        };

        let mixer = &layers.recurrent.self_attn;
        let got = weights::<Qkvz, _>(&mixer.in_proj_qkvz.codes, &mixer.in_proj_qkvz.scales, 4);
        let layer = "model.language_model.layers.5.linear_attn";
        let qkv = stored(&format!("{layer}.in_proj_qkv"), [10240, HIDDEN]);
        let gate = stored(&format!("{layer}.in_proj_z"), [6144, HIDDEN]);
        for chip in 0..2 {
            let chip_rows = &got[chip * 8192 * HIDDEN..][..8192 * HIDDEN];
            let (queries, rest) = chip_rows.split_at(1024 * HIDDEN);
            let (keys, rest) = rest.split_at(1024 * HIDDEN);
            let (values, gates) = rest.split_at(3072 * HIDDEN);
            let (q, rest) = qkv.split_at(2048 * HIDDEN);
            let (k, v) = rest.split_at(2048 * HIDDEN);
            same(queries, &q[chip * 1024 * HIDDEN..], "queries");
            same(keys, &k[chip * 1024 * HIDDEN..], "keys");
            same(values, &v[chip * 3072 * HIDDEN..], "values");
            same(gates, &gate[chip * 3072 * HIDDEN..], "gates");
        }

        let projection = &layers.attention.self_attn.qkv;
        let got = weights::<Qgkv, _>(&projection.codes, &projection.scales, 1);
        let layer = "model.language_model.layers.7.self_attn";
        let q = stored(&format!("{layer}.q_proj"), [12288, HIDDEN]);
        for head in 0..24 {
            let chip = &got[head / 12 * 7168 * HIDDEN..];
            let own = &q[head * 512 * HIDDEN..][..512 * HIDDEN];
            let (query, gate) = own.split_at(256 * HIDDEN);
            same(
                &chip[head % 12 * 256 * HIDDEN..][..query.len()],
                query,
                "query",
            );
            same(
                &chip[(3072 + head % 12 * 256) * HIDDEN..][..gate.len()],
                gate,
                "gate",
            );
        }

        let got = weights::<Reduce, _>(
            &layers.attention.mlp.fc2.codes,
            &layers.attention.mlp.fc2.scales,
            1,
        );
        let down = stored(
            "model.language_model.layers.7.mlp.down_proj",
            [HIDDEN, 17408],
        );
        for (at, row) in got.chunks_exact(8704).enumerate() {
            let (chip, output) = (at / HIDDEN, at % HIDDEN);
            same(row, &down[output * 17408 + chip * 8704..][..8704], "down");
        }
    }
}
