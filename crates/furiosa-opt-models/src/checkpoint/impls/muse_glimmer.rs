//! Muse Glimmer's tree: gated attention, norms whose epsilon and query scale the config gives, and
//! the language model beside the vision tower its checkpoint stores.

use furiosa_opt_kernels::models::decoder::catalog::{
    ActivatedGate, GatedAttention, NoPosition, NormalizedEmbedding, ScaledQueryNorm,
};
use furiosa_opt_kernels::models::decoder::muse_glimmer::ForCausalLM;
use furiosa_opt_kernels::models::decoder::rows::{Each, Together};
use furiosa_opt_kernels::modules::language::Readout;
use furiosa_opt_kernels::ops::functional::activation::elementwise::multiply::Scale;
use furiosa_opt_kernels::ops::functional::normalization::{Centered, Rms};

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

parameters! {
    NoPosition => Self,
}

parameters! {
    NormalizedEmbedding<Embedding, Norm> { 0: Embedding = "", 1: Norm = "" }
}

parameters! {
    ActivatedGate<Gate, Activation> { 0: Gate = "", 1: Activation = "" }
}

parameters! {
    GatedAttention<Attention, Gate, Multiply, Project> {
        attention: Attention = "",
        gate: Gate = "",
        multiply: Multiply = "",
        project: Project = "",
    }
}

parameters! {
    Together<Leaf> { 0: Leaf = "" }
}

parameters! {
    Each<Leaf> { 0: Leaf = "" }
}

parameters! {
    Centered<W> { 0: W = "" }
}

impl<Norm: Load, Factor: Load> Load for ScaledQueryNorm<Norm, Scale<Factor>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let norm = children.ask(l.field("0", "", Norm::load))?;
            // The key names the factor itself: a field below it would read a tensor.
            let factor =
                children.ask(l.field("1", "", |l| l.config("qk_scale_factor", Factor::load)))?;
            children
                .node(norm.zip(factor))
                .map(|(norm, factor)| Self(norm, Scale(factor)))
        })
    }
}

leaves! {
    ScaledQueryNorm<Norm, Scale> { 0: Norm, 1: Scale }
}

/// The norms after a branch, named `post_*`, add an epsilon of their own.
impl<W: Load, Epsilon: Load> Load for Rms<W, Epsilon> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let name = l.name();
            let after = (name.rsplit('.').next()).is_some_and(|own| own.starts_with("post_"));
            let key = if after {
                "post_norm_eps"
            } else {
                "rms_norm_eps"
            };
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", W::load))?;
            let epsilon = children.ask(l.field("epsilon", "", |l| l.config(key, Epsilon::load)))?;
            children
                .node(weight.zip(epsilon))
                .map(|(weight, epsilon)| Self { weight, epsilon })
        })
    }
}

leaves! {
    Rms<W, Epsilon> { weight: W, epsilon: Epsilon }
}

impl<Body: Load, Head: Load> Load for ForCausalLM<Readout<Body, Head>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            for vision in ["vision_tower", "vision_adapter", "vision_projection"] {
                l.ignore(&format!("model.{vision}"));
            }
            let mut children = Children::default();
            let body = children.ask(l.field("model", "model.language_model", Body::load))?;
            let head = children.ask(l.field("lm_head", "lm_head", Head::load))?;
            children
                .node(body.zip(head))
                .map(|(body, head)| Self(Readout(body, head)))
        })
    }
}

leaves! {
    ForCausalLM<Tree> { 0: Tree }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use furiosa_opt_kernels::models::decoder::muse_glimmer::{
        self, Hidden, Intermediate, KvWidth, Vocabulary,
    };
    use furiosa_opt_kernels::ops::functional::attention::geometry::QueryWidth;
    use furiosa_opt_kernels::tensor::parallel::Chip;
    use furiosa_opt_std::prelude::*;

    use crate::checkpoint::{Checkpoint, Transfer, load_at};
    use crate::tensor::{Lazy, Source, Tensor};
    use crate::{Dtype, Error};

    /// The tensors the published checkpoint stores: ones for scales, and zeros no load reads.
    fn stored() -> BTreeMap<String, Tensor<crate::host::Storage>> {
        const HIDDEN: usize = Hidden::SIZE;
        const INNER: usize = Intermediate::SIZE;
        const WIDTH: usize = QueryWidth::<4096>::SIZE;
        let zeros = |dtype: Dtype, shape: &[usize]| {
            let bytes = vec![0; dtype.size() * shape.iter().product::<usize>()];
            Tensor::from_bytes(bytes, shape.to_vec(), dtype).unwrap()
        };
        let root = "model.language_model";
        let table = zeros(Dtype::Bf16, &[Vocabulary::SIZE, HIDDEN]);
        let mut tensors = BTreeMap::from([
            ("lm_head.weight".into(), table.clone()),
            (format!("{root}.embed_tokens.weight"), table),
            (format!("{root}.norm.weight"), zeros(Dtype::Bf16, &[HIDDEN])),
            ("model.vision_tower.weight".into(), zeros(Dtype::Bf16, &[1])),
        ]);
        for layer in 0..muse_glimmer::ORDER.len() {
            let layer = format!("{root}.layers.{layer}");
            for side in [
                "input",
                "post_attention",
                "pre_feedforward",
                "post_feedforward",
            ] {
                let name = format!("{layer}.{side}_layernorm.weight");
                tensors.insert(name, zeros(Dtype::Bf16, &[HIDDEN]));
            }
            for (name, [rows, columns]) in [
                ("self_attn.q_proj", [WIDTH, HIDDEN]),
                ("self_attn.k_proj", [KvWidth::SIZE, HIDDEN]),
                ("self_attn.v_proj", [KvWidth::SIZE, HIDDEN]),
                ("self_attn.gate_proj", [WIDTH, HIDDEN]),
                ("self_attn.o_proj", [HIDDEN, WIDTH]),
                ("mlp.gate_proj", [INNER, HIDDEN]),
                ("mlp.up_proj", [INNER, HIDDEN]),
                ("mlp.down_proj", [HIDDEN, INNER]),
            ] {
                let grid = [rows / 128, columns / 128];
                let ones = 1f32.to_le_bytes().repeat(grid[0] * grid[1]);
                let scales = Tensor::from_bytes(ones, grid.to_vec(), Dtype::F32).unwrap();
                let weight = zeros(Dtype::F8E4M3, &[rows, columns]);
                tensors.insert(format!("{layer}.{name}.weight"), weight);
                tensors.insert(format!("{layer}.{name}.weight_scale"), scales);
            }
        }
        tensors
    }

    /// The model reads every language tensor its checkpoint stores and no other, names an absent
    /// one, and adds each side's own epsilon.
    #[test]
    fn takes_the_tensors_its_checkpoint_stores() {
        // An unoptimized build moves the tree through frames larger than a test thread's stack.
        let load = std::thread::Builder::new().stack_size(16 << 20);
        load.spawn(check_stored).unwrap().join().unwrap();
    }

    fn check_stored() {
        type Tree = <muse_glimmer::ForCausalLM as Transfer>::In<Lazy>;
        let config = serde_json::json!({
            "vocab_size": Vocabulary::SIZE, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
        });
        let mut checkpoint = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            tensors: stored(),
            ..Default::default()
        };
        let model: Tree = load_at(checkpoint.view(), "").unwrap();
        let (sliding, full) = &model.0.0.body.body.layers;
        // A padded scalar holds its value in the first cell.
        let value = |scalar: &Source<f32, Chip, m![1 # 8]>| {
            Arc::try_unwrap(scalar.to_host().unwrap())
                .unwrap_or_else(|_| panic!("a fresh read is unshared"))
                .into_vec()[0]
        };
        for layer in [
            &sliding[0].input_layernorm,
            &full[0].pre_feedforward_layernorm,
        ] {
            assert_eq!(value(&layer.epsilon), 1e-5);
        }
        for layer in [
            &sliding[0].post_attention_layernorm,
            &full[0].post_feedforward_layernorm,
        ] {
            assert_eq!(value(&layer.epsilon), 1e-8);
        }
        let query = &sliding[0].self_attn.attention.qkv.projection.query_norm;
        assert_eq!(value(&query.1.0), 3.87);
        let name = "model.language_model.layers.3.self_attn.gate_proj.weight";
        checkpoint.tensors.remove(name).unwrap();
        match load_at::<Tree>(checkpoint.view(), "").map(drop) {
            Err(Error::Missing(names)) => assert_eq!(names, [name]),
            other => panic!("{other:?}"),
        }
    }
}
