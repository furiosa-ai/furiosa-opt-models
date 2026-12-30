//! Gemma 4's tree: a scaled embedding its head shares, layers scaled by their `layer_scalar`, and
//! the language model beside the vision tower its checkpoint stores.

use crate::Error;
use crate::checkpoint::load::{RawReader, Target};
use crate::checkpoint::quantization::nvfp4_scales;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::models::decoder::gemma4::{
    ByKey, Gemma4ForCausalLM, Layers, ScaledEmbedding, ScaledLayer,
};
use furiosa_opt_kernels::models::decoder::rows::Together;
use furiosa_opt_kernels::modules::elementwise::Scale;
use furiosa_opt_kernels::modules::language::{Embedding, Readout};
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_std::prelude::*;

/// The table's rows scale by the square root of their width, rounded to BF16.
impl<V: AxisName, H: AxisName, W, Factor> Load
    for ScaledEmbedding<Together<Embedding<V, H, Chip, W>>, Scale<Factor>>
where
    Embedding<V, H, Chip, W>: Load,
    Factor: Target<RawReader<f32>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let table = children.ask(l.field("table", "", Load::load))?;
            let factor = children.ask(l.field("scale", "", |l| {
                l.constant(|_| {
                    let mut cells = vec![0.0; 8];
                    cells[0] = bf16::from_f32((H::SIZE as f32).sqrt()).to_f32();
                    Ok(Reader::ready(cells))
                })
            }))?;
            children
                .node(table.zip(factor))
                .map(|(table, factor)| Self {
                    table,
                    scale: Scale(factor),
                })
        })
    }
}

/// The gate and its factor quantize their input once, so a layer whose two scales differ is refused.
impl<Layer: Load, Scale: Load> Load for ScaledLayer<Layer, Scale> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let layer = loader.rename(&[("layer", ""), ("scale", "layer_scalar")], Self::build)?;
        let mut scale = |projection: &str| {
            let name = format!("mlp.{projection}");
            loader.field(&name, &name, |l| nvfp4_scales(l, ["input_scale"]))
        };
        let (gate, up) = (scale("gate_proj")?, scale("up_proj")?);
        match gate == up {
            true => Ok(layer),
            false => Err(Error::Unsupported {
                name: loader.name(),
                reason: "gate_proj and up_proj read one input at different scales".into(),
            }),
        }
    }
}

impl<Heads: Load> Load for ByKey<Heads> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("0", "", |l| l.beside("k_proj", Heads::load))
                .map(Self)
        })
    }
}

/// Each layer loads at its position among the layers of both kinds.
impl<Sliding: Load, Full: Load, const S: usize, const F: usize> Load
    for Layers<[Sliding; S], [Full; F]>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        fn at<T: Load, const N: usize>(
            loader: &mut Loader<'_>,
            positions: [usize; N],
        ) -> Result<[T; N], Error> {
            let mut children = Children::default();
            let layers = (positions.iter())
                .map(|position| {
                    let segment = position.to_string();
                    children.ask(loader.field(&segment, &segment, T::load))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let layers = children.node(layers.into_iter().collect::<Option<Vec<T>>>())?;
            Ok(layers.try_into().ok().expect("one layer per position"))
        }

        loader.strict(|l| {
            let (sliding, full) = Self::POSITIONS;
            let mut children = Children::default();
            let sliding = children.ask(at(l, sliding))?;
            let full = children.ask(at(l, full))?;
            children
                .node(sliding.zip(full))
                .map(|(sliding, full)| Self { sliding, full })
        })
    }
}

impl<Body: Load, Head: Load> Load for Gemma4ForCausalLM<Readout<Body, Head>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let nested = l
                .source()
                .names()
                .any(|name| name.starts_with("model.language_model."));
            let (prefix, table) = if nested {
                ("model.language_model", "model.language_model.embed_tokens")
            } else {
                ("model", "model.embed_tokens")
            };
            if nested {
                for vision in ["vision_tower", "embed_vision"] {
                    l.ignore(&format!("model.{vision}"));
                }
            }
            l.ties(&[table], |l| {
                let mut children = Children::default();
                let body = children.ask(l.field("model", prefix, Body::load))?;
                let head = children.ask(l.tied("lm_head", "lm_head", table, Head::load))?;
                children
                    .node(body.zip(head))
                    .map(|(body, head)| Self(Readout(body, head)))
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dtype;
    use crate::checkpoint::load::test::values;
    use crate::checkpoint::transfer::Source;
    use crate::checkpoint::{Checkpoint, Storage, Transfer, load_at};
    use crate::tensor::Tensor;
    use furiosa_opt_kernels::models::decoder::gemma4::{
        FULL, Hidden, Intermediate, SLIDING, Vocabulary, full, sliding,
    };
    use std::collections::BTreeMap;

    /// The tensors the published checkpoint stores: ones for scales, and zeros no load reads.
    fn stored() -> BTreeMap<String, Tensor<crate::tensor::host::Storage>> {
        const HIDDEN: usize = Hidden::SIZE;
        const INNER: usize = Intermediate::SIZE;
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
        let root = "model.language_model";
        let mut tensors = BTreeMap::from([
            (
                format!("{root}.embed_tokens.weight"),
                zeros(Dtype::Bf16, &[Vocabulary::SIZE, HIDDEN]),
            ),
            (format!("{root}.norm.weight"), zeros(Dtype::Bf16, &[HIDDEN])),
            ("model.vision_tower.weight".into(), zeros(Dtype::Bf16, &[1])),
            ("model.embed_vision.weight".into(), zeros(Dtype::Bf16, &[1])),
        ]);
        let (_, global) = Layers::<[(); SLIDING], [(); FULL]>::POSITIONS;
        for layer in 0..SLIDING + FULL {
            let sliding = !global.contains(&layer);
            let layer = format!("{root}.layers.{layer}");
            let [query, kv, head] = match sliding {
                true => {
                    use sliding::{Head, KvWidth, QueryWidth};
                    [QueryWidth::SIZE, KvWidth::SIZE, Head::SIZE]
                }
                false => {
                    use full::{Head, KvWidth, QueryWidth};
                    [QueryWidth::SIZE, KvWidth::SIZE, Head::SIZE]
                }
            };
            let mut plain = |name: &str, shape: &[usize]| {
                tensors.insert(format!("{layer}.{name}"), zeros(Dtype::Bf16, shape));
            };
            for side in [
                "input",
                "post_attention",
                "pre_feedforward",
                "post_feedforward",
            ] {
                plain(&format!("{side}_layernorm.weight"), &[HIDDEN]);
            }
            plain("layer_scalar", &[1]);
            plain("self_attn.q_proj.weight", &[query, HIDDEN]);
            plain("self_attn.k_proj.weight", &[kv, HIDDEN]);
            plain("self_attn.o_proj.weight", &[HIDDEN, query]);
            plain("self_attn.q_norm.weight", &[head]);
            plain("self_attn.k_norm.weight", &[head]);
            if sliding {
                plain("self_attn.v_proj.weight", &[kv, HIDDEN]);
            }
            for (name, [rows, columns]) in [
                ("gate_proj", [INNER, HIDDEN]),
                ("up_proj", [INNER, HIDDEN]),
                ("down_proj", [HIDDEN, INNER]),
            ] {
                let name = format!("{layer}.mlp.{name}");
                // Two codes a byte, a scale for each sixteen of them.
                let codes = zeros(Dtype::U8, &[rows, columns / 2]);
                let scales = zeros(Dtype::F8E4M3, &[rows, columns / 16]);
                tensors.insert(format!("{name}.weight"), codes);
                tensors.insert(format!("{name}.weight_scale"), scales);
                tensors.insert(format!("{name}.weight_scale_2"), one());
                tensors.insert(format!("{name}.input_scale"), one());
            }
        }
        tensors
    }

    /// The model reads every language tensor its checkpoint stores and no other: full layers take
    /// their values from the key weight, and the head shares the embedding's table.
    #[test]
    fn takes_the_tensors_its_checkpoint_stores() {
        // An unoptimized build moves the tree through frames larger than a test thread's stack.
        let load = std::thread::Builder::new().stack_size(16 << 20);
        load.spawn(check_stored).unwrap().join().unwrap();
    }

    fn check_stored() {
        type Tree = <Gemma4ForCausalLM as Transfer>::In<Storage>;
        let config = serde_json::json!({
            "vocab_size": Vocabulary::SIZE, "tie_word_embeddings": true,
        });
        let mut checkpoint = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            tensors: stored(),
        };
        let model: Tree = load_at(checkpoint.view(), "").unwrap();
        let factor: &Source<f32, Chip, m![1 # 8]> = &model.0.0.body.embedding.scale.0;
        let factor = values(factor)[0];
        // The square root of 5376 is 73.32, whose nearest BF16 is 73.5.
        assert_eq!(factor, 73.5);
        drop(model);

        let two = Tensor::<crate::tensor::host::Storage>::from_bytes(
            2f32.to_le_bytes().to_vec(),
            vec![],
            Dtype::F32,
        )
        .unwrap();
        let (name, _) = (checkpoint.tensors.iter())
            .find(|(name, _)| name.ends_with("layers.7.mlp.up_proj.input_scale"))
            .unwrap();
        let name = name.clone();
        checkpoint.tensors.insert(name, two);
        let refused = load_at::<Tree>(checkpoint.view(), "");
        assert!(matches!(refused, Err(Error::Unsupported { .. })));
    }
}
