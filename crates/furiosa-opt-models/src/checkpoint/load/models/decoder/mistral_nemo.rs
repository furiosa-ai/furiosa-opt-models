//! Mistral-NeMo's FP8 weights in the two-chip layouts of its kernel: a chip holds half of the hidden
//! features of the embedding and layer norms, and half of the heads and output rows, or of the down
//! projection's inputs.

use crate::checkpoint::codec::TensorView;
use crate::checkpoint::codec::positive;
use crate::checkpoint::load::modules::embedding::embedding_table;
use crate::checkpoint::load::{Target, padded};
use crate::checkpoint::{Children, Load, Loader, Reader};
use crate::{Dtype, Error};
use furiosa_opt_kernels::models::decoder::mistral::nemo::{
    Chips, DownSlabs, EPSILON, ForCausalLM, HalfHidden, Layers, LocalHidden, MlpSlabs, OSlabs,
    QkvScaleElem, QkvSlabs, ScaleScalar, fused_head,
};
use furiosa_opt_kernels::models::decoder::mistral::{
    Head, Hidden, Intermediate, KvWidth, QueryWidth, Vocabulary,
};
use furiosa_opt_kernels::modules::language::{Argmax, Greedy};
use furiosa_opt_kernels::modules::linear::Linear;
use furiosa_opt_kernels::modules::normalization::RmsNorm;
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_kernels::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;

const HIDDEN: usize = Hidden::SIZE;
const INNER: usize = Intermediate::SIZE;
const QKV: [(&str, usize); 3] = [
    ("q_proj", QueryWidth::SIZE),
    ("k_proj", KvWidth::SIZE),
    ("v_proj", KvWidth::SIZE),
];

/// Row blocks of a cluster, each on slices of its own.
const BLOCKS: usize = 4;
/// Column runs of a row block, one a slice.
const PARTS: usize = 64;

/// A chip's row-major codes, `width` a row, slab by slab: a cluster takes half of the rows, a slice
/// a run of the columns of a block of them, and a slab packs four rows by sixteen columns at a time.
fn slabs(codes: &[f8e4m3], width: usize) -> Vec<f8e4m3> {
    let rows = codes.len() / width;
    assert!(rows.is_multiple_of(2 * BLOCKS * 4) && width.is_multiple_of(PARTS * 16));
    let (block, run) = (rows / 2 / BLOCKS, width / PARTS);
    let slab = |first: usize, part: usize| {
        let columns = move || (part * run..(part + 1) * run).step_by(16);
        (first..first + block).step_by(4).flat_map(move |four| {
            columns().flat_map(move |column| (four..four + 4).map(move |row| row * width + column))
        })
    };
    let blocks = (0..rows).step_by(block);
    let mut packed = Vec::with_capacity(codes.len());
    for at in blocks.flat_map(|first| (0..PARTS).flat_map(move |part| slab(first, part))) {
        packed.extend_from_slice(&codes[at..at + 16]);
    }
    packed
}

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
fn codes(loader: &mut Loader<'_>, out: usize, width: usize) -> Result<Reader<Vec<f8e4m3>>, Error> {
    loader.reader(
        |dtype, stored| {
            Loader::same_shape(stored, &[out, width])?;
            match dtype {
                Dtype::F8E4M3 => Ok(()),
                dtype => Err(format!("stored as {dtype}, the leaf holds E4M3")),
            }
        },
        |view| view.codes(),
    )
}

/// Projection `name`'s codes, each chip's `half` of them, `packed` a row, in its slices' slabs.
fn projection(
    loader: &mut Loader<'_>,
    name: &str,
    [out, width]: [usize; 2],
    half: impl Fn(&[f8e4m3], usize) -> [Vec<f8e4m3>; 2] + Send + Sync + 'static,
    packed: usize,
) -> Result<Reader<Vec<f8e4m3>>, Error> {
    let codes = loader.field(name, name, |l| {
        l.field("weight", "weight", |l| codes(l, out, width))
    })?;
    Ok(Reader::new(move || {
        let halves = half(&codes.read()?, width);
        Ok((halves.iter())
            .flat_map(|half| slabs(half, packed))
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
                    let [scale] = l.floats(&[])?.read()?[..] else {
                        unreachable!("a scalar holds one value");
                    };
                    // The kernel divides by it, so its reciprocal must be finite too.
                    let normal = |scale: f32| match scale.is_normal() {
                        true => Ok(scale),
                        false => Err("scale must be a normal FP32".into()),
                    };
                    let checked = positive(scale).and_then(normal);
                    checked.map_err(|reason| Error::InvalidData {
                        name: l.name(),
                        reason,
                    })
                })
            }))
        })
        .collect::<Result<Vec<_>, _>>()?;
    children.node(read.into_iter().collect())
}

/// The inverse of the input scale the projections `names` share.
fn inverse(loader: &mut Loader<'_>, names: &[&str]) -> Result<Reader<Vec<f32>>, Error> {
    let read = scales(loader, names, "input_scale")?;
    match read.iter().all(|&scale| scale == read[0]) {
        true => Ok(Reader::ready(padded::<{ ScaleScalar::SIZE }>(
            [1.0 / read[0]; Chips::SIZE],
        ))),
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
fn gains(loader: &mut Loader<'_>) -> Result<Reader<Vec<bf16>>, Error> {
    let (name, dtype) = loader.expect_shape(&[HIDDEN])?;
    TensorView::admit_bf16(dtype, &name)?;
    let stored = loader.stored(&name);
    Ok(Reader::new(move || {
        let view = stored.view();
        Ok((view.bf16(&name)?.chunks_exact(size_of::<bf16>()))
            .map(<bf16 as ScalarBytes>::from_le_bytes)
            .collect())
    }))
}

impl<X: Memory> Load for Layers<X>
where
    X::Tensor<bf16, Chips, HalfHidden>: Target<Reader<Vec<bf16>>>,
    X::Tensor<f32, Chips, ScaleScalar>: Target<Reader<Vec<f32>>>,
    X::Tensor<f32, Chips, QkvScaleElem>: Target<Reader<Vec<f32>>>,
    X::Tensor<f8e4m3, Chips, QkvSlabs>: Target<Reader<Vec<f8e4m3>>>,
    X::Tensor<f8e4m3, Chips, OSlabs>: Target<Reader<Vec<f8e4m3>>>,
    X::Tensor<f8e4m3, Chips, MlpSlabs>: Target<Reader<Vec<f8e4m3>>>,
    X::Tensor<f8e4m3, Chips, DownSlabs>: Target<Reader<Vec<f8e4m3>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        const ATTENTION: &str = "self_attn";
        const MLP: &str = "mlp";
        let names = QKV.map(|(name, _)| name);
        loader.strict(|l| {
            let mut children = Children::default();
            let input_norm = children.ask(l.field("input_norm", "input_layernorm", |l| {
                l.field("weight", "weight", |l| l.leaf(gains))
            }))?;
            let post_norm =
                children.ask(l.field("post_norm", "post_attention_layernorm", |l| {
                    l.field("weight", "weight", |l| l.leaf(gains))
                }))?;
            let mut inverted = |children: &mut Children, tree, module, names: &[&str]| {
                children.ask(l.field(tree, module, |l| l.leaf(|l| inverse(l, names))))
            };
            let qkv_inv = inverted(&mut children, "qkv_inv", ATTENTION, &names)?;
            let o_inv = inverted(&mut children, "o_inv", ATTENTION, &["o_proj"])?;
            let mlp_inv = inverted(&mut children, "mlp_inv", MLP, &["gate_proj", "up_proj"])?;
            let down_inv = inverted(&mut children, "down_inv", MLP, &["down_proj"])?;
            let mut scaled = |children: &mut Children, tree, module, name| {
                children.ask(l.field(tree, module, |l| {
                    l.leaf(|l| {
                        let scale = combined(l, &[name])?[0];
                        Ok(Reader::ready(padded::<{ ScaleScalar::SIZE }>(
                            [scale; Chips::SIZE],
                        )))
                    })
                }))
            };
            let o_scale = scaled(&mut children, "o_scale", ATTENTION, "o_proj")?;
            let gate_scale = scaled(&mut children, "gate_scale", MLP, "gate_proj")?;
            let up_scale = scaled(&mut children, "up_scale", MLP, "up_proj")?;
            let down_scale = scaled(&mut children, "down_scale", MLP, "down_proj")?;
            let qkv_scale = children.ask(l.field("qkv_scale", ATTENTION, |l| {
                l.leaf(|l| {
                    let scales = combined(l, &names)?;
                    let heads: Vec<f32> = (0..QkvScaleElem::SIZE)
                        .map(|row| match fused_head(row / Head::SIZE) {
                            0..16 => scales[0],
                            16..20 => scales[1],
                            _ => scales[2],
                        })
                        .collect();
                    Ok(Reader::ready(heads.repeat(Chips::SIZE)))
                })
            }))?;
            let qkv_codes = children.ask(l.field("qkv_codes", ATTENTION, |l| {
                l.leaf(|l| {
                    let mut children = Children::default();
                    let read = QKV.map(|(name, out)| {
                        children.ask(l.field(name, name, |l| {
                            l.field("weight", "weight", |l| codes(l, out, HIDDEN))
                        }))
                    });
                    let read: Vec<_> = read.into_iter().collect::<Result<_, _>>()?;
                    let read = children.node(read.into_iter().collect::<Option<Vec<_>>>())?;
                    Ok(Reader::new(move || {
                        let parts = read
                            .iter()
                            .map(Reader::read)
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
                                slabs(&ordered, HIDDEN)
                            })
                            .collect())
                    }))
                })
            }))?;
            // Each chip's half of the rows.
            let halves = |rows: &[f8e4m3], _: usize| {
                let (first, second) = rows.split_at(rows.len() / 2);
                [first.to_vec(), second.to_vec()]
            };
            let o_codes = children.ask(l.field("o_codes", ATTENTION, |l| {
                let shape = [HIDDEN, QueryWidth::SIZE];
                l.leaf(|l| projection(l, "o_proj", shape, halves, QueryWidth::SIZE))
            }))?;
            let mut widened = |children: &mut Children, tree, name| {
                children.ask(l.field(tree, MLP, |l| {
                    l.leaf(|l| projection(l, name, [INNER, HIDDEN], halves, HIDDEN))
                }))
            };
            let gate_codes = widened(&mut children, "gate_codes", "gate_proj")?;
            let up_codes = widened(&mut children, "up_codes", "up_proj")?;
            let down_codes = children.ask(l.field("down_codes", MLP, |l| {
                l.leaf(|l| projection(l, "down_proj", [HIDDEN, INNER], columns, INNER / 2))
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

impl<X: Memory, Stack: Load> Load for ForCausalLM<X, Stack>
where
    <X as Memory>::Tensor<bf16, Chips, m![Vocabulary, { Symbol<LocalHidden> }]>:
        Target<Reader<Vec<bf16>>>,
    RmsNorm<
        Hidden,
        F32<EPSILON>,
        Chips,
        Parameter<m![Hidden], Chips, X::Tensor<bf16, Chips, m![Hidden]>>,
    >: Load,
    Greedy<
        Hidden,
        Vocabulary,
        Linear<
            X::Tensor<bf16, Chips, m![Vocabulary, Hidden]>,
            X::Tensor<f32, Chips, m![Vocabulary]>,
        >,
        Argmax<Vocabulary, Chips, X::Tensor<i32, Chips, m![Vocabulary]>>,
    >: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embed_tokens =
                children.ask(l.field("embed_tokens", "model.embed_tokens", |l| {
                    l.field("weight", "weight", |l| {
                        l.leaf(|l| {
                            let table = embedding_table::<Vocabulary, Hidden>(l)?;
                            Ok(Reader::new(move || {
                                Ok(columns(&table.read()?.into_vec(), HIDDEN).concat())
                            }))
                        })
                    })
                }))?;
            let layers = children.ask(l.layered("layers", "model.layers", Stack::load))?;
            let norm = children.ask(l.field("norm", "model.norm", Load::load))?;
            let lm_head = children.ask(l.field("lm_head", "lm_head", Load::load))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{Checkpoint, Loader};
    use crate::tensor::{Tensor, host};
    use furiosa_opt_kernels::models::decoder::mistral::nemo::DEPTH;
    use std::collections::BTreeMap;

    /// The tensors the published checkpoint stores: ones for scales, and zeros no load reads.
    fn stored() -> BTreeMap<String, Tensor<crate::tensor::host::Storage>> {
        let zeros = |dtype: Dtype, shape: &[usize]| {
            let bytes = vec![0; dtype.size() * shape.iter().product::<usize>()];
            Tensor::<crate::tensor::host::Storage>::from_bytes(bytes, shape.to_vec(), dtype)
                .unwrap()
        };
        let one = || {
            Tensor::<crate::tensor::host::Storage>::from_bytes(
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

    /// Every code lies in the slab of its row block and column run, four rows by sixteen columns.
    #[test]
    fn packs_codes_by_the_slices_that_hold_them() {
        let (rows, width) = (64, 2048);
        let (block, run) = (rows / 2 / BLOCKS, width / PARTS);
        let code = |row: usize, column: usize| (row * 31 + column * 7 + column / 128) as u8;
        let codes: Vec<_> = (0..rows * width)
            .map(|at| <f8e4m3 as ScalarBytes>::from_le_bytes(&[code(at / width, at % width)]))
            .collect();
        let packed = f8e4m3::to_buf(&slabs(&codes, width));
        for (row, column) in (0..rows).flat_map(|row| (0..width).map(move |at| (row, at))) {
            let slab = (row / block * PARTS + column / run) * block * run;
            let tile = (row % block / 4 * (run / 16) + column % run / 16) * 64;
            let at = slab + tile + row % 4 * 16 + column % 16;
            assert_eq!(packed[at], code(row, column), "row {row}, column {column}");
        }
    }

    /// The model reads every tensor its checkpoint stores and no other, names an absent one, and
    /// refuses projections that read one activation at two scales.
    #[test]
    fn takes_the_tensors_its_checkpoint_stores() {
        let config = serde_json::json!({"vocab_size": Vocabulary::SIZE});
        let mut checkpoint = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            tensors: stored(),
        };
        let load = |checkpoint: &Checkpoint| {
            Loader::new(checkpoint)
                .load_at::<ForCausalLM<host::Storage>>("")
                .map(drop)
        };
        load(&checkpoint).unwrap();

        let name = "model.layers.3.mlp.up_proj.weight";
        let weight = checkpoint.tensors.remove(name).unwrap();
        match load(&checkpoint) {
            Err(Error::Missing(names)) => assert_eq!(names, [name]),
            other => panic!("{other:?}"),
        }
        checkpoint.tensors.insert(name.into(), weight);

        let two = Tensor::<crate::tensor::host::Storage>::from_bytes(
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
