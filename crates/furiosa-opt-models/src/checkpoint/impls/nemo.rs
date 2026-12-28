//! Mistral-NeMo's FP8 weights in the two-chip layouts of its kernel: a chip holds half of the hidden
//! features of the embedding and layer norms, and half of the heads and output rows, or of the down
//! projection's inputs.

use std::sync::Arc;

use furiosa_opt_kernels::models::decoder::mistral::nemo::{
    Chips, DEPTH, DownSlabs, EPSILON, ForCausalLM, HalfHidden, Layers, LocalHidden, MlpSlabs,
    OSlabs, QkvScaleElem, QkvSlabs, ScaleScalar, fused_head, pack_slab,
};
use furiosa_opt_kernels::models::decoder::mistral::{
    Head, Hidden, Intermediate, KvWidth, QueryWidth, Vocabulary,
};
use furiosa_opt_kernels::modules::language::Greedy;
use furiosa_opt_kernels::ops::functional::linear::Affine;
use furiosa_opt_kernels::ops::functional::linear::argmax::Argmax;
use furiosa_opt_kernels::ops::functional::normalization::RmsNorm;
use furiosa_opt_kernels::tensor::Weight;
use furiosa_opt_kernels::tensor::memory::{Hbm, Memory, StackedTensor};
use furiosa_opt_std::prelude::*;

use super::ops::embedding_table;
use super::{RawReader, Target, load_raw, ready_raw};
use crate::checkpoint::{Checkpoint, Children, Load, Loader};
use crate::{Dtype, Error};

const HIDDEN: usize = Hidden::SIZE;
const INNER: usize = Intermediate::SIZE;
const QKV: [(&str, usize); 3] = [
    ("q_proj", QueryWidth::SIZE),
    ("k_proj", KvWidth::SIZE),
    ("v_proj", KvWidth::SIZE),
];

type Norm<X> = RmsNorm<
    Hidden,
    EPSILON,
    Chips,
    Weight<m![Hidden], Chips, <X as Memory>::Tensor<bf16, Chips, m![Hidden]>>,
>;
type LmHead<X> = Greedy<
    Hidden,
    Vocabulary,
    Affine<
        <X as Memory>::Tensor<bf16, Chips, m![Vocabulary, Hidden]>,
        <X as Memory>::Tensor<f32, Chips, m![Vocabulary]>,
    >,
    Argmax<Vocabulary, Chips, <X as Memory>::Tensor<i32, Chips, m![Vocabulary]>>,
>;
type Embedding<X> = <X as Memory>::Tensor<bf16, Chips, m![Vocabulary, { Symbol<LocalHidden> }]>;
type Stack<X, D, S> = <X as Memory>::Layered<DEPTH, D, Chips, S>;

/// Each chip's half of the columns of `width`-wide rows, chip by chip.
fn columns<T: Copy>(rows: &[T], width: usize) -> [Vec<T>; 2] {
    let half = width / 2;
    [0, half].map(|start| {
        (rows.chunks_exact(width))
            .flat_map(|row| row[start..start + half].iter().copied())
            .collect()
    })
}

/// The finite E4M3 codes at the loader's position, `out` rows of `width`.
fn codes(loader: &mut Loader<'_>, out: usize, width: usize) -> Result<RawReader<f8e4m3>, Error> {
    let (name, (dtype, shape)) = loader.header()?;
    if dtype != Dtype::F8E4M3 || shape != [out, width] {
        return Err(Error::InvalidData {
            name,
            reason: format!("{dtype} of shape {shape:?}, the leaf holds E4M3 of [{out}, {width}]"),
        });
    }
    let stored = loader.stored(&name);
    Ok(Arc::new(move || {
        let view = stored.view(&name)?;
        let codes: Vec<_> = (view.data().iter())
            .map(|&code| <f8e4m3 as ScalarBytes>::from_le_bytes(&[code]))
            .collect();
        match codes.iter().all(|code| code.to_f32().is_finite()) {
            true => Ok(codes),
            false => Err(Error::InvalidData {
                name: name.clone(),
                reason: "weight codes must be finite".into(),
            }),
        }
    }))
}

/// Projection `name`'s codes, each chip's `half` of them packed for its slices.
fn projection<const BLOCKS: usize>(
    loader: &mut Loader<'_>,
    name: &str,
    [out, width]: [usize; 2],
    half: fn(&[f8e4m3], usize) -> [Vec<f8e4m3>; 2],
    packed: [usize; 2],
) -> Result<RawReader<f8e4m3>, Error> {
    let codes = loader.field(name, name, |l| {
        l.field("weight", "weight", |l| codes(l, out, width))
    })?;
    Ok(Arc::new(move || {
        let [rows, columns] = packed;
        let halves = half(&codes()?, width);
        Ok((halves.iter())
            .flat_map(|half| pack_slab(half, 1, rows, columns, BLOCKS, 64))
            .collect())
    }))
}

/// Each chip's half of the rows.
fn halves<T: Copy>(rows: &[T], _: usize) -> [Vec<T>; 2] {
    let (first, second) = rows.split_at(rows.len() / 2);
    [first.to_vec(), second.to_vec()]
}

/// The query, key and value codes, each chip's half of every one fused by head.
fn fused(loader: &mut Loader<'_>) -> Result<RawReader<f8e4m3>, Error> {
    let mut children = Children::default();
    let read = QKV.map(|(name, out)| {
        children.ask(loader.field(name, name, |l| {
            l.field("weight", "weight", |l| codes(l, out, HIDDEN))
        }))
    });
    let read: Vec<_> = read.into_iter().collect::<Result<_, _>>()?;
    let read = children.node(read.into_iter().collect::<Option<Vec<_>>>())?;
    Ok(Arc::new(move || {
        let parts = read
            .iter()
            .map(|codes| codes())
            .collect::<Result<Vec<_>, _>>()?;
        let head = Head::SIZE * HIDDEN;
        Ok((0..2)
            .flat_map(|chip| {
                let local: Vec<_> = (parts.iter())
                    .flat_map(|rows| rows.chunks_exact(rows.len() / 2).nth(chip))
                    .flatten()
                    .copied()
                    .collect();
                let ordered: Vec<_> = (0..local.len() / head)
                    .flat_map(|at| &local[fused_head(at) * head..][..head])
                    .copied()
                    .collect();
                pack_slab(&ordered, 1, ordered.len() / HIDDEN, HIDDEN, 4, 64)
            })
            .collect())
    }))
}

/// The positive FP32 scale `leaf` of each of the projections `names`.
fn scales(loader: &mut Loader<'_>, names: &[&str], leaf: &str) -> Result<Vec<f32>, Error> {
    let mut children = Children::default();
    let read = (names.iter())
        .map(|name| {
            children.ask(loader.field(name, name, |l| {
                l.field(leaf, leaf, |l| {
                    let [scale] = l.floats(&[])?()?[..] else {
                        unreachable!("a scalar holds one value");
                    };
                    match scale.is_normal() && scale > 0.0 {
                        true => Ok(scale),
                        false => Err(Error::InvalidData {
                            name: l.name(),
                            reason: "scale must be finite and positive".into(),
                        }),
                    }
                })
            }))
        })
        .collect::<Result<Vec<_>, _>>()?;
    children.node(read.into_iter().collect())
}

/// `value` in the first of a slice word's elements, on both chips.
fn scalar(value: f32) -> RawReader<f32> {
    let mut word = vec![0.0; ScaleScalar::SIZE];
    word[0] = value;
    ready_raw(word.repeat(Chips::SIZE))
}

/// The inverse of the input scale the projections `names` share.
fn inverse(loader: &mut Loader<'_>, names: &[&str]) -> Result<RawReader<f32>, Error> {
    let read = scales(loader, names, "input_scale")?;
    match read.iter().all(|&scale| scale == read[0]) {
        true => Ok(scalar(1.0 / read[0])),
        false => Err(Error::Unsupported {
            name: loader.name(),
            reason: format!(
                "{} read one activation at different input scales",
                names.join(", ")
            ),
        }),
    }
}

/// `input_scale * weight_scale` of each of the projections `names`.
fn combined(loader: &mut Loader<'_>, names: &[&str]) -> Result<Vec<f32>, Error> {
    let mut children = Children::default();
    let input = children.ask(scales(loader, names, "input_scale"))?;
    let weight = children.ask(scales(loader, names, "weight_scale"))?;
    let (input, weight) = children.node(input.zip(weight))?;
    Ok(input.iter().zip(&weight).map(|(x, w)| x * w).collect())
}

/// A layer norm's gains: the chips' halves in turn are the whole row.
fn gains(loader: &mut Loader<'_>) -> Result<RawReader<bf16>, Error> {
    let (name, (dtype, shape)) = loader.header()?;
    Checkpoint::admit_bf16(dtype, &name)?;
    if shape != [HIDDEN] {
        return Err(Error::InvalidData {
            name,
            reason: format!("shape {shape:?}, the leaf holds [{HIDDEN}]"),
        });
    }
    let stored = loader.stored(&name);
    Ok(Arc::new(move || {
        let view = stored.view(&name)?;
        Ok(
            (Checkpoint::bf16(&view, &name)?.chunks_exact(size_of::<bf16>()))
                .map(<bf16 as ScalarBytes>::from_le_bytes)
                .collect(),
        )
    }))
}

impl<X: Memory> Load for Layers<X>
where
    Stack<X, bf16, HalfHidden>: Target<RawReader<bf16>>,
    Stack<X, f32, ScaleScalar>: Target<RawReader<f32>>,
    Stack<X, f32, QkvScaleElem>: Target<RawReader<f32>>,
    Stack<X, f8e4m3, QkvSlabs>: Target<RawReader<f8e4m3>>,
    Stack<X, f8e4m3, OSlabs>: Target<RawReader<f8e4m3>>,
    Stack<X, f8e4m3, MlpSlabs>: Target<RawReader<f8e4m3>>,
    Stack<X, f8e4m3, DownSlabs>: Target<RawReader<f8e4m3>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        const ATTENTION: &str = "self_attn";
        const MLP: &str = "mlp";
        let names = QKV.map(|(name, _)| name);
        loader.strict(|l| {
            let mut children = Children::default();
            let input_norm = children.ask(l.field("input_norm", "input_layernorm", |l| {
                l.field("weight", "weight", |l| load_raw(l, gains))
            }))?;
            let post_norm =
                children.ask(l.field("post_norm", "post_attention_layernorm", |l| {
                    l.field("weight", "weight", |l| load_raw(l, gains))
                }))?;
            let mut inverted = |children: &mut Children, tree, module, names: &[&str]| {
                children.ask(l.field(tree, module, |l| load_raw(l, |l| inverse(l, names))))
            };
            let qkv_inv = inverted(&mut children, "qkv_inv", ATTENTION, &names)?;
            let o_inv = inverted(&mut children, "o_inv", ATTENTION, &["o_proj"])?;
            let mlp_inv = inverted(&mut children, "mlp_inv", MLP, &["gate_proj", "up_proj"])?;
            let down_inv = inverted(&mut children, "down_inv", MLP, &["down_proj"])?;
            let mut scaled = |children: &mut Children, tree, module, name| {
                children.ask(l.field(tree, module, |l| {
                    load_raw(l, |l| Ok(scalar(combined(l, &[name])?[0])))
                }))
            };
            let o_scale = scaled(&mut children, "o_scale", ATTENTION, "o_proj")?;
            let gate_scale = scaled(&mut children, "gate_scale", MLP, "gate_proj")?;
            let up_scale = scaled(&mut children, "up_scale", MLP, "up_proj")?;
            let down_scale = scaled(&mut children, "down_scale", MLP, "down_proj")?;
            let qkv_scale = children.ask(l.field("qkv_scale", ATTENTION, |l| {
                load_raw(l, |l| {
                    let scales = combined(l, &names)?;
                    let heads: Vec<f32> = (0..QkvScaleElem::SIZE)
                        .map(|row| match fused_head(row / Head::SIZE) {
                            0..16 => scales[0],
                            16..20 => scales[1],
                            _ => scales[2],
                        })
                        .collect();
                    Ok(ready_raw(heads.repeat(Chips::SIZE)))
                })
            }))?;
            let qkv_codes =
                children.ask(l.field("qkv_codes", ATTENTION, |l| load_raw(l, fused)))?;
            let o_codes = children.ask(l.field("o_codes", ATTENTION, |l| {
                let shape = [HIDDEN, QueryWidth::SIZE];
                let packed = [HIDDEN / 2, QueryWidth::SIZE];
                load_raw(l, |l| projection::<4>(l, "o_proj", shape, halves, packed))
            }))?;
            let mut widened = |children: &mut Children, tree, name| {
                children.ask(l.field(tree, MLP, |l| {
                    let packed = [INNER / 2, HIDDEN];
                    load_raw(l, |l| {
                        projection::<4>(l, name, [INNER, HIDDEN], halves, packed)
                    })
                }))
            };
            let gate_codes = widened(&mut children, "gate_codes", "gate_proj")?;
            let up_codes = widened(&mut children, "up_codes", "up_proj")?;
            let down_codes = children.ask(l.field("down_codes", MLP, |l| {
                let packed = [HIDDEN, INNER / 2];
                load_raw(l, |l| {
                    projection::<4>(l, "down_proj", [HIDDEN, INNER], columns, packed)
                })
            }))?;
            let layers = || {
                Some(Self {
                    input_norm: input_norm?,
                    qkv_inv: qkv_inv?,
                    qkv_codes: qkv_codes?,
                    qkv_scale: qkv_scale?,
                    o_inv: o_inv?,
                    o_codes: o_codes?,
                    o_scale: o_scale?,
                    post_norm: post_norm?,
                    mlp_inv: mlp_inv?,
                    gate_codes: gate_codes?,
                    gate_scale: gate_scale?,
                    up_codes: up_codes?,
                    up_scale: up_scale?,
                    down_inv: down_inv?,
                    down_codes: down_codes?,
                    down_scale: down_scale?,
                })
            };
            children.node(layers())
        })
    }
}

leaves! {
    [] Layers<Hbm>;
    In<X> = Layers<X>;
    {
        input_norm: StackedTensor<bf16, Chips, HalfHidden, DEPTH>,
        qkv_inv: StackedTensor<f32, Chips, ScaleScalar, DEPTH>,
        qkv_codes: StackedTensor<f8e4m3, Chips, QkvSlabs, DEPTH>,
        qkv_scale: StackedTensor<f32, Chips, QkvScaleElem, DEPTH>,
        o_inv: StackedTensor<f32, Chips, ScaleScalar, DEPTH>,
        o_codes: StackedTensor<f8e4m3, Chips, OSlabs, DEPTH>,
        o_scale: StackedTensor<f32, Chips, ScaleScalar, DEPTH>,
        post_norm: StackedTensor<bf16, Chips, HalfHidden, DEPTH>,
        mlp_inv: StackedTensor<f32, Chips, ScaleScalar, DEPTH>,
        gate_codes: StackedTensor<f8e4m3, Chips, MlpSlabs, DEPTH>,
        gate_scale: StackedTensor<f32, Chips, ScaleScalar, DEPTH>,
        up_codes: StackedTensor<f8e4m3, Chips, MlpSlabs, DEPTH>,
        up_scale: StackedTensor<f32, Chips, ScaleScalar, DEPTH>,
        down_inv: StackedTensor<f32, Chips, ScaleScalar, DEPTH>,
        down_codes: StackedTensor<f8e4m3, Chips, DownSlabs, DEPTH>,
        down_scale: StackedTensor<f32, Chips, ScaleScalar, DEPTH>,
    }
}

impl<X: Memory> Load for ForCausalLM<X>
where
    Embedding<X>: Target<RawReader<bf16>>,
    Layers<X>: Load,
    Norm<X>: Load,
    LmHead<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embed_tokens =
                children.ask(l.field("embed_tokens", "model.embed_tokens", |l| {
                    l.field("weight", "weight", |l| {
                        load_raw(l, |l| {
                            let table = embedding_table::<Vocabulary, Hidden>(l)?;
                            Ok(Arc::new(move || {
                                Ok(columns(&table()?.into_vec(), HIDDEN).concat())
                            }))
                        })
                    })
                }))?;
            let layers = children.ask(l.layered("layers", "model.layers", Layers::load))?;
            let norm = children.ask(l.field("norm", "model.norm", Norm::<X>::load))?;
            let lm_head = children.ask(l.field("lm_head", "lm_head", LmHead::<X>::load))?;
            let model = || {
                Some(Self {
                    embed_tokens: embed_tokens?,
                    layers: layers?,
                    norm: norm?,
                    lm_head: lm_head?,
                })
            };
            children.node(model())
        })
    }
}

leaves! {
    [] ForCausalLM<Hbm>;
    In<X> = ForCausalLM<X>;
    {
        embed_tokens: Embedding<Hbm>,
        layers: Layers<Hbm>,
        norm: Norm<Hbm>,
        lm_head: LmHead<Hbm>,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::checkpoint::load_at;
    use crate::tensor::{Lazy, Tensor};

    /// The tensors the published checkpoint stores: ones for scales, and zeros no load reads.
    fn stored() -> BTreeMap<String, Tensor<crate::host::Storage>> {
        let zeros = |dtype: Dtype, shape: &[usize]| {
            let bytes = vec![0; dtype.size() * shape.iter().product::<usize>()];
            Tensor::<crate::host::Storage>::from_bytes(bytes, shape.to_vec(), dtype).unwrap()
        };
        let one = || {
            Tensor::<crate::host::Storage>::from_bytes(
                1f32.to_le_bytes().to_vec(),
                vec![],
                Dtype::F32,
            )
            .unwrap()
        };
        let table = [Vocabulary::SIZE, HIDDEN];
        let mut tensors = BTreeMap::from([
            ("lm_head.weight".into(), zeros(Dtype::Bf16, &table)),
            (
                "model.embed_tokens.weight".into(),
                zeros(Dtype::Bf16, &table),
            ),
            ("model.norm.weight".into(), zeros(Dtype::Bf16, &[HIDDEN])),
        ]);
        for layer in 0..DEPTH {
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                let name = format!("model.layers.{layer}.{norm}.weight");
                tensors.insert(name, zeros(Dtype::Bf16, &[HIDDEN]));
            }
            for (name, shape) in [
                ("self_attn.q_proj", [QueryWidth::SIZE, HIDDEN]),
                ("self_attn.k_proj", [KvWidth::SIZE, HIDDEN]),
                ("self_attn.v_proj", [KvWidth::SIZE, HIDDEN]),
                ("self_attn.o_proj", [HIDDEN, QueryWidth::SIZE]),
                ("mlp.gate_proj", [INNER, HIDDEN]),
                ("mlp.up_proj", [INNER, HIDDEN]),
                ("mlp.down_proj", [HIDDEN, INNER]),
            ] {
                let name = format!("model.layers.{layer}.{name}");
                tensors.insert(format!("{name}.weight"), zeros(Dtype::F8E4M3, &shape));
                tensors.insert(format!("{name}.input_scale"), one());
                tensors.insert(format!("{name}.weight_scale"), one());
            }
        }
        tensors
    }

    /// The model reads every tensor its checkpoint stores and no other, names an absent one, and
    /// refuses projections that read one activation at two scales.
    #[test]
    fn takes_the_tensors_its_checkpoint_stores() {
        let config = serde_json::json!({"vocab_size": Vocabulary::SIZE});
        let mut checkpoint = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            tensors: stored(),
            ..Default::default()
        };
        let load =
            |checkpoint: &Checkpoint| load_at::<ForCausalLM<Lazy>>(checkpoint.view(), "").map(drop);
        load(&checkpoint).unwrap();

        let name = "model.layers.3.mlp.up_proj.weight";
        let weight = checkpoint.tensors.remove(name).unwrap();
        match load(&checkpoint) {
            Err(Error::Missing(names)) => assert_eq!(names, [name]),
            other => panic!("{other:?}"),
        }
        checkpoint.tensors.insert(name.into(), weight);

        let two = Tensor::<crate::host::Storage>::from_bytes(
            2f32.to_le_bytes().to_vec(),
            vec![],
            Dtype::F32,
        )
        .unwrap();
        let name = "model.layers.7.self_attn.k_proj.input_scale";
        checkpoint.tensors.insert(name.into(), two);
        assert!(matches!(load(&checkpoint), Err(Error::Unsupported { .. })));
    }
}
