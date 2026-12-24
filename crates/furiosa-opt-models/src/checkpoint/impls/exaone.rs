//! K-EXAONE checkpoint tree. Preserve chip-major expert images across the
//! storage, host and device representations without expanding packed FP4.
use super::{HostReader, Target, load_host, load_host_const, ready_vec};
use crate::checkpoint::{
    Checkpoint, Children, LeafOp, Load, LoadError, Loader, PatchOp, Path, Transfer,
    quantization::nvfp4_scales,
};
use crate::tensor::{Delta, Source, Storage, Tensor};
use furiosa_opt_kernels::{
    models::decoder::exaone_moe::{Chips, *},
    modules::feedforward::{exaone::Routed, moe::TopK},
    ops::linear::{Linear, exaone::Router, sharded::Sharded},
    tensor::{
        axis::Eight,
        memory::{Hbm, Memory},
        quant::exaone::{Count, Experts, Groups, Local, Projection, ROUND_UP, Stripe},
    },
};
use furiosa_opt_std::{prelude::*, runtime::HostBuffer};
use head::Local as VocabShard;
use safetensors::Dtype;
use std::sync::Arc;

impl Transfer for ForCausalLM<Routed<Hidden, Hbm>, head::Head<Hbm>, Hbm> {
    type In<X: Memory> = ForCausalLM<Routed<Hidden, X>, head::Head<X>, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(ForCausalLM {
            model: path.push("model", |p| {
                <Model<Routed<Hidden, Hbm>, Hbm> as Transfer>::map::<From, To, O>(
                    &from.model,
                    op,
                    p,
                )
            })?,
            lm_head: path.push("lm_head", |p| {
                <head::Head<Hbm> as Transfer>::map::<From, To, O>(&from.lm_head, op, p)
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("model", |p| {
            <Model<Routed<Hidden, Hbm>, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.model,
                &patch.model,
                op,
                p,
            )
        })?;
        path.push("lm_head", |p| {
            <head::Head<Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.lm_head,
                &patch.lm_head,
                op,
                p,
            )
        })?;
        Ok(())
    }
}
impl<X: Memory> Load for ForCausalLM<Routed<Hidden, X>, head::Head<X>, X>
where
    Model<Routed<Hidden, X>, X>: Load,
    head::Head<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.ignore("mtp");
            let mut children = Children::default();
            let model = children.ask(l.field("model", "model", Load::load))?;
            let lm_head = children.ask(l.field("lm_head", "lm_head", Load::load))?;
            children
                .node(model.zip(lm_head))
                .map(|(model, lm_head)| Self { model, lm_head })
        })
    }
}
impl Transfer for Model<Routed<Hidden, Hbm>, Hbm> {
    type In<X: Memory> = Model<Routed<Hidden, X>, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Model {
            embed_tokens: path.push("embed_tokens", |p| {
                <Embeddings<Vocabulary, Hbm> as Transfer>::map::<From, To, O>(
                    &from.embed_tokens,
                    op,
                    p,
                )
            })?,
            layers: path.push("layers", |p| {
                <Layers<Routed<Hidden, Hbm>, Hbm> as Transfer>::map::<From, To, O>(
                    &from.layers,
                    op,
                    p,
                )
            })?,
            norm: path.push("norm", |p| {
                <Norm<Hidden, Hbm> as Transfer>::map::<From, To, O>(&from.norm, op, p)
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("embed_tokens", |p| {
            <Embeddings<Vocabulary, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.embed_tokens,
                &patch.embed_tokens,
                op,
                p,
            )
        })?;
        path.push("layers", |p| {
            <Layers<Routed<Hidden, Hbm>, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.layers,
                &patch.layers,
                op,
                p,
            )
        })?;
        path.push("norm", |p| {
            <Norm<Hidden, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.norm,
                &patch.norm,
                op,
                p,
            )
        })?;
        Ok(())
    }
}
impl<X: Memory> Load for Model<Routed<Hidden, X>, X>
where
    Embeddings<Vocabulary, X>: Load,
    Layers<Routed<Hidden, X>, X>: Load,
    Norm<Hidden, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embed_tokens = children.ask(l.field("embed_tokens", "embed_tokens", Load::load))?;
            let layers = children.ask(l.field("layers", "layers", Load::load))?;
            let norm = children.ask(l.field("norm", "norm", Load::load))?;
            children.node(embed_tokens.zip(layers).zip(norm)).map(
                |((embed_tokens, layers), norm)| Self {
                    embed_tokens,
                    layers,
                    norm,
                },
            )
        })
    }
}
impl<V: AxisName> Transfer for Embeddings<V, Hbm> {
    type In<X: Memory> = Embeddings<V, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Embeddings {
            weight: path.push("weight", |p| {
                <Sharded<LocalHidden, V, Hidden, V, Chips, Hbm> as Transfer>::map::<From, To, O>(
                    &from.weight,
                    op,
                    p,
                )
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            <Sharded<LocalHidden, V, Hidden, V, Chips, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.weight,
                &patch.weight,
                op,
                p,
            )
        })?;
        Ok(())
    }
}
impl<V: AxisName, X: Memory> Load for Embeddings<V, X>
where
    Sharded<LocalHidden, V, Hidden, V, Chips, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", Load::load))?;
            children.node(weight).map(|weight| Self { weight })
        })
    }
}
impl Transfer for Layers<Routed<Hidden, Hbm>, Hbm> {
    type In<X: Memory> = Layers<Routed<Hidden, X>, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Layers {
            dense: path.push("dense", |p| {
                <Layer<Mlp<Dense, DenseLocal, Hbm>, Hbm> as Transfer>::map::<From, To, O>(
                    &from.dense,
                    op,
                    p,
                )
            })?,
            sparse: path.push("sparse", |p| {
                <[Layer<Moe<Routed<Hidden, Hbm>, Hbm>, Hbm>; DEPTH - 1] as Transfer>::map::<
                    From,
                    To,
                    O,
                >(&from.sparse, op, p)
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("dense", |p| {
            <Layer<Mlp<Dense, DenseLocal, Hbm>, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.dense,
                &patch.dense,
                op,
                p,
            )
        })?;
        path.push("sparse", |p| {
            <[Layer<Moe<Routed<Hidden, Hbm>, Hbm>, Hbm>; DEPTH - 1] as Transfer>::patch::<
                Target,
                Patch,
                O,
            >(&mut target.sparse, &patch.sparse, op, p)
        })?;
        Ok(())
    }
}
impl<X: Memory> Load for Layers<Routed<Hidden, X>, X>
where
    Layer<Mlp<Dense, DenseLocal, X>, X>: Load,
    Layer<Moe<Routed<Hidden, X>, X>, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let dense = l.field("dense", "0", Load::load)?;
            let sparse = (1..DEPTH)
                .map(|i| l.field(&format!("sparse.{}", i - 1), &i.to_string(), Load::load))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Self {
                dense,
                sparse: sparse.try_into().ok().expect("one sparse layer per index"),
            })
        })
    }
}
impl<F: Transfer> Transfer for Layer<F, Hbm> {
    type In<X: Memory> = Layer<F::In<X>, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Layer {
            input_layernorm: path.push("input_layernorm", |p| {
                <Norm<Hidden, Hbm> as Transfer>::map::<From, To, O>(&from.input_layernorm, op, p)
            })?,
            self_attn: path.push("self_attn", |p| {
                <Attention<Hbm> as Transfer>::map::<From, To, O>(&from.self_attn, op, p)
            })?,
            post_attention_layernorm: path.push("post_attention_layernorm", |p| {
                <Norm<Hidden, Hbm> as Transfer>::map::<From, To, O>(
                    &from.post_attention_layernorm,
                    op,
                    p,
                )
            })?,
            mlp: path.push("mlp", |p| {
                <F as Transfer>::map::<From, To, O>(&from.mlp, op, p)
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("input_layernorm", |p| {
            <Norm<Hidden, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.input_layernorm,
                &patch.input_layernorm,
                op,
                p,
            )
        })?;
        path.push("self_attn", |p| {
            <Attention<Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.self_attn,
                &patch.self_attn,
                op,
                p,
            )
        })?;
        path.push("post_attention_layernorm", |p| {
            <Norm<Hidden, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.post_attention_layernorm,
                &patch.post_attention_layernorm,
                op,
                p,
            )
        })?;
        path.push("mlp", |p| {
            <F as Transfer>::patch::<Target, Patch, O>(&mut target.mlp, &patch.mlp, op, p)
        })?;
        Ok(())
    }
}
impl<X: Memory, F> Load for Layer<F, X>
where
    Norm<Hidden, X>: Load,
    Attention<X>: Load,
    F: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let input_layernorm =
                children.ask(l.field("input_layernorm", "input_layernorm", Load::load))?;
            let self_attn = children.ask(l.field("self_attn", "self_attn", Load::load))?;
            let post_attention_layernorm = children.ask(l.field(
                "post_attention_layernorm",
                "post_attention_layernorm",
                Load::load,
            ))?;
            let mlp = children.ask(l.field("mlp", "mlp", Load::load))?;
            children
                .node(
                    input_layernorm
                        .zip(self_attn)
                        .zip(post_attention_layernorm)
                        .zip(mlp),
                )
                .map(
                    |(((input_layernorm, self_attn), post_attention_layernorm), mlp)| Self {
                        input_layernorm,
                        self_attn,
                        post_attention_layernorm,
                        mlp,
                    },
                )
        })
    }
}
impl Transfer for Attention<Hbm> {
    type In<X: Memory> = Attention<X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Attention {
            q_proj: path.push("q_proj", |p| {
                <Column<Query, LocalQuery, Hbm> as Transfer>::map::<From, To, O>(
                    &from.q_proj,
                    op,
                    p,
                )
            })?,
            k_proj: path.push("k_proj", |p| {
                <Column<Kv, LocalKv, Hbm> as Transfer>::map::<From, To, O>(&from.k_proj, op, p)
            })?,
            v_proj: path.push("v_proj", |p| {
                <Column<Kv, LocalKv, Hbm> as Transfer>::map::<From, To, O>(&from.v_proj, op, p)
            })?,
            q_norm: path.push("q_norm", |p| {
                <Norm<Head, Hbm> as Transfer>::map::<From, To, O>(&from.q_norm, op, p)
            })?,
            k_norm: path.push("k_norm", |p| {
                <Norm<Head, Hbm> as Transfer>::map::<From, To, O>(&from.k_norm, op, p)
            })?,
            o_proj: path.push("o_proj", |p| {
                <Row<Query, LocalQuery, Hbm> as Transfer>::map::<From, To, O>(&from.o_proj, op, p)
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("q_proj", |p| {
            <Column<Query, LocalQuery, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.q_proj,
                &patch.q_proj,
                op,
                p,
            )
        })?;
        path.push("k_proj", |p| {
            <Column<Kv, LocalKv, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.k_proj,
                &patch.k_proj,
                op,
                p,
            )
        })?;
        path.push("v_proj", |p| {
            <Column<Kv, LocalKv, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.v_proj,
                &patch.v_proj,
                op,
                p,
            )
        })?;
        path.push("q_norm", |p| {
            <Norm<Head, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.q_norm,
                &patch.q_norm,
                op,
                p,
            )
        })?;
        path.push("k_norm", |p| {
            <Norm<Head, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.k_norm,
                &patch.k_norm,
                op,
                p,
            )
        })?;
        path.push("o_proj", |p| {
            <Row<Query, LocalQuery, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.o_proj,
                &patch.o_proj,
                op,
                p,
            )
        })?;
        Ok(())
    }
}
impl<X: Memory> Load for Attention<X>
where
    Column<Query, LocalQuery, X>: Load,
    Column<Kv, LocalKv, X>: Load,
    Norm<Head, X>: Load,
    Row<Query, LocalQuery, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let q_proj = children.ask(l.field("q_proj", "q_proj", Load::load))?;
            let k_proj = children.ask(l.field("k_proj", "k_proj", Load::load))?;
            let v_proj = children.ask(l.field("v_proj", "v_proj", Load::load))?;
            let q_norm = children.ask(l.field("q_norm", "q_norm", Load::load))?;
            let k_norm = children.ask(l.field("k_norm", "k_norm", Load::load))?;
            let o_proj = children.ask(l.field("o_proj", "o_proj", Load::load))?;
            children
                .node(
                    q_proj
                        .zip(k_proj)
                        .zip(v_proj)
                        .zip(q_norm)
                        .zip(k_norm)
                        .zip(o_proj),
                )
                .map(
                    |(((((q_proj, k_proj), v_proj), q_norm), k_norm), o_proj)| Self {
                        q_proj,
                        k_proj,
                        v_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                    },
                )
        })
    }
}
impl Transfer for Moe<Routed<Hidden, Hbm>, Hbm> {
    type In<X: Memory> = Moe<Routed<Hidden, X>, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Moe {
            routed: path.push("routed", |p| {
                <Routed<Hidden, Hbm> as Transfer>::map::<From, To, O>(&from.routed, op, p)
            })?,
            shared_experts: path.push("shared_experts", |p| {
                <Mlp<Shared, LocalShared, Hbm> as Transfer>::map::<From, To, O>(
                    &from.shared_experts,
                    op,
                    p,
                )
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("routed", |p| {
            <Routed<Hidden, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.routed,
                &patch.routed,
                op,
                p,
            )
        })?;
        path.push("shared_experts", |p| {
            <Mlp<Shared, LocalShared, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.shared_experts,
                &patch.shared_experts,
                op,
                p,
            )
        })?;
        Ok(())
    }
}
impl<X: Memory> Load for Moe<Routed<Hidden, X>, X>
where
    Routed<Hidden, X>: Load,
    Mlp<Shared, LocalShared, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let routed = children.ask(l.field("routed", "", Load::load))?;
            let shared_experts =
                children.ask(l.field("shared_experts", "shared_experts", Load::load))?;
            children
                .node(routed.zip(shared_experts))
                .map(|(routed, shared_experts)| Self {
                    routed,
                    shared_experts,
                })
        })
    }
}
impl<W: AxisName, L: AxisName> Transfer for Mlp<W, L, Hbm> {
    type In<X: Memory> = Mlp<W, L, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Mlp {
            gate_proj: path.push("gate_proj", |p| {
                <Column<W, L, Hbm> as Transfer>::map::<From, To, O>(&from.gate_proj, op, p)
            })?,
            up_proj: path.push("up_proj", |p| {
                <Column<W, L, Hbm> as Transfer>::map::<From, To, O>(&from.up_proj, op, p)
            })?,
            down_proj: path.push("down_proj", |p| {
                <Row<W, L, Hbm> as Transfer>::map::<From, To, O>(&from.down_proj, op, p)
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("gate_proj", |p| {
            <Column<W, L, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.gate_proj,
                &patch.gate_proj,
                op,
                p,
            )
        })?;
        path.push("up_proj", |p| {
            <Column<W, L, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.up_proj,
                &patch.up_proj,
                op,
                p,
            )
        })?;
        path.push("down_proj", |p| {
            <Row<W, L, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.down_proj,
                &patch.down_proj,
                op,
                p,
            )
        })?;
        Ok(())
    }
}
impl<X: Memory, W: AxisName, L: AxisName> Load for Mlp<W, L, X>
where
    Column<W, L, X>: Load,
    Row<W, L, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let gate_proj = children.ask(l.field("gate_proj", "gate_proj", Load::load))?;
            let up_proj = children.ask(l.field("up_proj", "up_proj", Load::load))?;
            let down_proj = children.ask(l.field("down_proj", "down_proj", Load::load))?;
            children.node(gate_proj.zip(up_proj).zip(down_proj)).map(
                |((gate_proj, up_proj), down_proj)| Self {
                    gate_proj,
                    up_proj,
                    down_proj,
                },
            )
        })
    }
}
impl<H: AxisName> Transfer for Routed<H, Hbm> {
    type In<X: Memory> = Routed<H, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Routed {
            router: path.push("router", |p| {
                <Router<H, Hbm> as Transfer>::map::<From, To, O>(&from.router, op, p)
            })?,
            experts: path.push("experts", |p| {
                <Experts<H, Hbm> as Transfer>::map::<From, To, O>(&from.experts, op, p)
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("router", |p| {
            <Router<H, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.router,
                &patch.router,
                op,
                p,
            )
        })?;
        path.push("experts", |p| {
            <Experts<H, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.experts,
                &patch.experts,
                op,
                p,
            )
        })?;
        Ok(())
    }
}
impl<X: Memory, H: AxisName> Load for Routed<H, X>
where
    Router<H, X>: Load,
    Experts<H, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let router = children.ask(l.field("router", "", Load::load))?;
            let experts = children.ask(l.field("experts", "experts", Load::load))?;
            children
                .node(router.zip(experts))
                .map(|(router, experts)| Self { router, experts })
        })
    }
}
impl<H: AxisName> Transfer for Router<H, Hbm> {
    type In<X: Memory> = Router<H, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Router {
            gate: path.push("gate", |p| {
                <Linear<H, Count, Chips, HbmTensor<bf16, Chips, m![Count, H]>> as Transfer>::map::<
                    From,
                    To,
                    O,
                >(&from.gate, op, p)
            })?,
            e_score_correction_bias: path.push("e_score_correction_bias", |p| {
                <HbmTensor<f32, Chips, m![Count]> as Transfer>::map::<From, To, O>(
                    &from.e_score_correction_bias,
                    op,
                    p,
                )
            })?,
            order: path.push("order", |p| {
                <TopK<Count, Eight, Chips, HbmTensor<i32, Chips, m![Count]>> as Transfer>::map::<
                    From,
                    To,
                    O,
                >(&from.order, op, p)
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("gate", |p| {
            <Linear<H, Count, Chips, HbmTensor<bf16, Chips, m![Count, H]>> as Transfer>::patch::<
                Target,
                Patch,
                O,
            >(&mut target.gate, &patch.gate, op, p)
        })?;
        path.push("e_score_correction_bias", |p| {
            <HbmTensor<f32, Chips, m![Count]> as Transfer>::patch::<Target, Patch, O>(
                &mut target.e_score_correction_bias,
                &patch.e_score_correction_bias,
                op,
                p,
            )
        })?;
        path.push("order", |p| {
            <TopK<Count, Eight, Chips, HbmTensor<i32, Chips, m![Count]>> as Transfer>::patch::<
                Target,
                Patch,
                O,
            >(&mut target.order, &patch.order, op, p)
        })?;
        Ok(())
    }
}
impl<X: Memory, H: AxisName> Load for Router<H, X>
where
    Linear<H, Count, Chips, X::Tensor<bf16, Chips, m![Count, H]>>: Load,
    X::Tensor<f32, Chips, m![Count]>: Load,
    TopK<Count, Eight, Chips, X::Tensor<i32, Chips, m![Count]>>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let gate = children.ask(l.field("gate", "gate", Load::load))?;
            let e_score_correction_bias = children.ask(l.field(
                "e_score_correction_bias",
                "e_score_correction_bias",
                Load::load,
            ))?;
            let order = children.ask(l.field("order", "", Load::load))?;
            children
                .node(gate.zip(e_score_correction_bias).zip(order))
                .map(|((gate, e_score_correction_bias), order)| Self {
                    gate,
                    e_score_correction_bias,
                    order,
                })
        })
    }
}
impl<H: AxisName> Transfer for Experts<H, Hbm> {
    type In<X: Memory> = Experts<H, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Experts {
            gate_proj: path.push("gate_proj", |p| {
                <Projection<H, Local, Hbm> as Transfer>::map::<From, To, O>(&from.gate_proj, op, p)
            })?,
            up_proj: path.push("up_proj", |p| {
                <Projection<H, Local, Hbm> as Transfer>::map::<From, To, O>(&from.up_proj, op, p)
            })?,
            down_proj: path.push("down_proj", |p| {
                <Projection<Local, H, Hbm> as Transfer>::map::<From, To, O>(&from.down_proj, op, p)
            })?,
            reciprocal: path.push("reciprocal", |p| {
                <HbmTensor<f32, Chips, m![Count, 8]> as Transfer>::map::<From, To, O>(
                    &from.reciprocal,
                    op,
                    p,
                )
            })?,
            decode_factors: path.push("decode_factors", |p| {
                <HbmTensor<f32, Chips, m![Count, 8]> as Transfer>::map::<From, To, O>(
                    &from.decode_factors,
                    op,
                    p,
                )
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("gate_proj", |p| {
            <Projection<H, Local, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.gate_proj,
                &patch.gate_proj,
                op,
                p,
            )
        })?;
        path.push("up_proj", |p| {
            <Projection<H, Local, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.up_proj,
                &patch.up_proj,
                op,
                p,
            )
        })?;
        path.push("down_proj", |p| {
            <Projection<Local, H, Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.down_proj,
                &patch.down_proj,
                op,
                p,
            )
        })?;
        path.push("reciprocal", |p| {
            <HbmTensor<f32, Chips, m![Count, 8]> as Transfer>::patch::<Target, Patch, O>(
                &mut target.reciprocal,
                &patch.reciprocal,
                op,
                p,
            )
        })?;
        path.push("decode_factors", |p| {
            <HbmTensor<f32, Chips, m![Count, 8]> as Transfer>::patch::<Target, Patch, O>(
                &mut target.decode_factors,
                &patch.decode_factors,
                op,
                p,
            )
        })?;
        Ok(())
    }
}
impl<I: AxisName, J: AxisName> Transfer for Projection<I, J, Hbm> {
    type In<X: Memory> = Projection<I, J, X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Projection {
            codes: path.push("codes", |p| {
                <HbmTensor<f4e2m1, Chips, m![Count, J, I]> as Transfer>::map::<From, To, O>(
                    &from.codes,
                    op,
                    p,
                )
            })?,
            scales:
                path.push("scales", |p| {
                    <HbmTensor<f8e4m3, Chips, m![Count, Stripe, Groups]> as Transfer>::map::<
                        From,
                        To,
                        O,
                    >(&from.scales, op, p)
                })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("codes", |p| {
            <HbmTensor<f4e2m1, Chips, m![Count, J, I]> as Transfer>::patch::<Target, Patch, O>(
                &mut target.codes,
                &patch.codes,
                op,
                p,
            )
        })?;
        path.push("scales", |p| {
            <HbmTensor<f8e4m3, Chips, m![Count, Stripe, Groups]> as Transfer>::patch::<
                Target,
                Patch,
                O,
            >(&mut target.scales, &patch.scales, op, p)
        })?;
        Ok(())
    }
}
impl Transfer for head::Head<Hbm> {
    type In<X: Memory> = head::Head<X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(head::Head {
            weight: path.push("weight", |p| {
                <head::Packed<Hbm> as Transfer>::map::<From, To, O>(&from.weight, op, p)
            })?,
            bias: path.push("bias", |p| {
                <HbmTensor<f32, Chips, m![VocabShard]> as Transfer>::map::<From, To, O>(
                    &from.bias, op, p,
                )
            })?,
            indices: path.push("indices", |p| {
                <HbmTensor<i32, Chips, m![VocabShard]> as Transfer>::map::<From, To, O>(
                    &from.indices,
                    op,
                    p,
                )
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            <head::Packed<Hbm> as Transfer>::patch::<Target, Patch, O>(
                &mut target.weight,
                &patch.weight,
                op,
                p,
            )
        })?;
        path.push("bias", |p| {
            <HbmTensor<f32, Chips, m![VocabShard]> as Transfer>::patch::<Target, Patch, O>(
                &mut target.bias,
                &patch.bias,
                op,
                p,
            )
        })?;
        path.push("indices", |p| {
            <HbmTensor<i32, Chips, m![VocabShard]> as Transfer>::patch::<Target, Patch, O>(
                &mut target.indices,
                &patch.indices,
                op,
                p,
            )
        })?;
        Ok(())
    }
}
impl Transfer for head::Packed<Hbm> {
    type In<X: Memory> = head::Packed<X>;
    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(head::Packed {
            matrix: path.push("matrix", |p| {
                <HbmTensor<bf16, Chips, head::Order> as Transfer>::map::<From, To, O>(
                    &from.matrix,
                    op,
                    p,
                )
            })?,
        })
    }
    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("matrix", |p| {
            <HbmTensor<bf16, Chips, head::Order> as Transfer>::patch::<Target, Patch, O>(
                &mut target.matrix,
                &patch.matrix,
                op,
                p,
            )
        })?;
        Ok(())
    }
}

impl<X: Memory> Load for head::Head<X>
where
    X::Tensor<bf16, Chips, head::Order>: Target<HostReader<bf16, m![{ Chips }, { head::Order }]>>,
    X::Tensor<f32, Chips, m![VocabShard]>: Target<HostReader<f32, m![{ Chips }, VocabShard]>>,
    X::Tensor<i32, Chips, m![VocabShard]>: Target<HostReader<i32, m![{ Chips }, VocabShard]>>,
{
    fn load(l: &mut Loader<'_>) -> Result<Self, LoadError> {
        use head::{Block, Chunk, Local, Pass};
        l.strict(|l| {
            let matrix = l.field("weight", "weight", |l| {
                load_host::<bf16, m![{ Chips }, { head::Order }], _>(l, |l| {
                    l.compare()?;
                    let (name, (dtype, shape)) = l.header()?;
                    Checkpoint::admit::<bf16, m![Vocabulary, Hidden], m![Vocabulary, Hidden]>(
                        dtype, shape, &name,
                    )?;
                    let stored = l.source().tensor(&name).expect("header found this tensor");
                    Ok(Arc::new(move || {
                        let rows = Checkpoint::value::<
                            bf16,
                            m![Vocabulary, Hidden],
                            m![Vocabulary, Hidden],
                        >(&stored.view(&name), &name)?
                        .into_vec();
                        let mut packed = Vec::with_capacity(rows.len());
                        for chip in rows.chunks_exact(Local::SIZE * Hidden::SIZE) {
                            for pass in (0..Block::SIZE).step_by(Pass::SIZE) {
                                for block in chip.chunks_exact(Block::SIZE * Hidden::SIZE) {
                                    for feature in (0..Hidden::SIZE).step_by(Chunk::SIZE) {
                                        for output in pass..pass + Pass::SIZE {
                                            let start = output * Hidden::SIZE + feature;
                                            packed.extend_from_slice(
                                                &block[start..start + Chunk::SIZE],
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        Ok(HostTensor::from_vec(packed))
                    }))
                })
            })?;
            let bias = load_host_const::<f32, m![{ Chips }, Local], _>(l, |_| {
                Ok(ready_vec(vec![0.; Vocabulary::SIZE]))
            })?;
            let indices = load_host_const::<i32, m![{ Chips }, Local], _>(l, |_| {
                Ok(ready_vec((0..Vocabulary::SIZE as i32).rev().collect()))
            })?;
            Ok(Self {
                weight: head::Packed { matrix },
                bias,
                indices,
            })
        })
    }
}

impl<H: AxisName> Load for Experts<H, Storage> {
    fn load(cx: &mut Loader<'_>) -> Result<Self, LoadError> {
        cx.strict(|cx| {
            let mut children = Children::default();
            let gate = children.ask(read(cx, "gate_proj", Split::Output))?;
            let up = children.ask(read(cx, "up_proj", Split::Output))?;
            let down = children.ask(read(cx, "down_proj", Split::Input))?;
            let (((gate_proj, gate_scale), (up_proj, up_scale)), (down_proj, down_scale)) =
                children.node(gate.zip(up).zip(down))?;
            let mut values = vec![0.0; Count::SIZE * 8];
            for e in 0..Count::SIZE {
                values[e * 8] = gate_scale[e];
                values[e * 8 + 2] = up_scale[e];
                values[e * 8 + 4] = down_scale[e];
            }
            let decode_factors = cx.field("decode_factors", "", |cx| {
                let mut factors = values.clone();
                for (e, packet) in factors.chunks_exact_mut(8).enumerate() {
                    for (projection, pair) in packet[..6].chunks_exact_mut(2).enumerate() {
                        let terms = decode_pair(pair[0]).ok_or_else(|| LoadError::InvalidData {
                            name: cx.path(),
                            reason: format!("expert {e} projection {projection} cannot restore all BF16 coefficients using two terms"),
                        })?;
                        pair.copy_from_slice(&terms);
                    }
                }
                Ok(Source::new(move || Ok(HostTensor::from_vec(factors.repeat(Chips::SIZE)))))
            })?;
            let reciprocal = cx.field("reciprocal", "", |_| {
                Ok(Source::new(move || Ok(HostTensor::from_vec(values.repeat(Chips::SIZE)))))
            })?;
            Ok(Self {
                gate_proj,
                up_proj,
                down_proj,
                reciprocal,
                decode_factors,
            })
        })
    }
}

#[derive(Clone, Copy)]
enum Split {
    Input,
    Output,
}

// A packed expert bank is updated as a unit. An absent bank preserves every leaf.
impl<H: AxisName> Load for Experts<H, Delta> {
    fn load(cx: &mut Loader<'_>) -> Result<Self, LoadError> {
        if !cx.has_under() {
            return Ok(Self {
                gate_proj: Projection {
                    codes: None,
                    scales: None,
                },
                up_proj: Projection {
                    codes: None,
                    scales: None,
                },
                down_proj: Projection {
                    codes: None,
                    scales: None,
                },
                reciprocal: None,
                decode_factors: None,
            });
        }
        let bank = Experts::<H, Storage>::load(cx)?;
        Ok(Self {
            gate_proj: Projection {
                codes: Some(bank.gate_proj.codes),
                scales: Some(bank.gate_proj.scales),
            },
            up_proj: Projection {
                codes: Some(bank.up_proj.codes),
                scales: Some(bank.up_proj.scales),
            },
            down_proj: Projection {
                codes: Some(bank.down_proj.codes),
                scales: Some(bank.down_proj.scales),
            },
            reciprocal: Some(bank.reciprocal),
            decode_factors: Some(bank.decode_factors),
        })
    }
}
fn read<I: AxisName, O: AxisName>(
    cx: &mut Loader<'_>,
    projection: &str,
    split: Split,
) -> Result<(Projection<I, O, Storage>, Vec<f32>), LoadError> {
    let (codes, scales, reciprocal) = inspect::<I, O>(cx, projection, split)?;
    Ok((
        Projection {
            codes: codes.source(cx.path()),
            scales: scales.source(cx.path()),
        },
        reciprocal,
    ))
}

struct Image {
    tensors: Vec<Tensor<Storage>>,
    layout: (usize, usize, Order),
}

impl Image {
    fn bytes(&self) -> Vec<u8> {
        let bytes = self
            .tensors
            .iter()
            .map(|t| t.bytes().expect("validated checkpoint tensor"))
            .collect::<Vec<_>>();
        let (shard, run, order) = self.layout;
        pack(&bytes, shard, run, order)
    }
    fn source<D: MaterializableScalar, S: M + 'static>(self, name: String) -> Source<D, Chips, S> {
        Source::new(move || {
            HostTensor::try_from(HostBuffer::from_vec(self.bytes())).map_err(|error| {
                LoadError::InvalidData {
                    name: name.clone(),
                    reason: error.to_string(),
                }
            })
        })
    }
}

fn inspect<I: AxisName, O: AxisName>(
    cx: &mut Loader<'_>,
    projection: &str,
    split: Split,
) -> Result<(Image, Image, Vec<f32>), LoadError> {
    const {
        assert!(I::SIZE.is_multiple_of(16));
    }
    let (rows, columns) = match split {
        Split::Output => (O::SIZE * Chips::SIZE, I::SIZE),
        Split::Input => (O::SIZE, I::SIZE * Chips::SIZE),
    };
    let mut codes = Vec::with_capacity(Count::SIZE);
    let mut scales = Vec::with_capacity(Count::SIZE);
    let mut reciprocal = vec![0.0; Count::SIZE];
    let mut children = Children::default();
    let mut complete = true;
    for expert in 0..Count::SIZE {
        let path = format!("{expert}.{projection}");
        cx.field(projection, &path, |cx| -> Result<(), LoadError> {
            for (dst, leaf, dtype, divisor) in [
                (&mut codes, "weight_packed", Dtype::U8, 2),
                (&mut scales, "weight_scale", Dtype::F8_E4M3, 16),
            ] {
                let read = cx.field(leaf, leaf, |cx| {
                    let (name, view) = cx.tensor()?;
                    let shape = [rows, columns / divisor];
                    if view.dtype() != dtype || view.shape() != shape {
                        return Err(LoadError::InvalidData {
                            name,
                            reason: format!(
                                "expected {dtype:?} {shape:?}, found {:?} {:?}",
                                view.dtype(),
                                view.shape()
                            ),
                        });
                    }
                    dst.push(cx.source().tensor(&name).expect("validated expert"));
                    Ok(())
                });
                complete &= children.ask(read)?.is_some();
            }
            match children.ask(nvfp4_scales(cx, ["weight_global_scale"]))? {
                Some([global]) => reciprocal[expert] = global.recip(),
                None => complete = false,
            }
            Ok(())
        })?;
    }
    children.node(complete.then_some(()))?;

    let recipe = |divisor| {
        let shard = I::SIZE * O::SIZE / divisor;
        let run = match split {
            Split::Output => shard,
            Split::Input => I::SIZE / divisor,
        };
        let order = match (split, divisor, I::SIZE, O::SIZE) {
            (Split::Output, 16, 6144, _) => Order::GateScales,
            (Split::Input, 2, 512, 6144) => Order::DownCodes,
            _ => Order::Rows,
        };

        (shard, run, order)
    };
    Ok((
        Image {
            tensors: codes,
            layout: recipe(2),
        },
        Image {
            tensors: scales,
            layout: recipe(16),
        },
        reciprocal,
    ))
}
#[derive(Copy, Clone)]
enum Order {
    Rows,
    GateScales,
    DownCodes,
}

/// Find two terms that produce the same rounded coefficient as the checkpoint. A normal E2M1 magnitude is
/// 1 or 1.5 times a power of two. The E4M3 scale supplies one of eight
/// normalized significands. Scaling by powers of two commutes with rounding
/// in the normal range, so sixteen comparisons cover every nonzero product.
fn decode_pair(r: f32) -> Option<[f32; 2]> {
    // Include subnormal E4M3 blocks, whose smallest value is 2^-9.
    if !(2.0_f32.powi(-80)..=2.0_f32.powi(80)).contains(&r) {
        return None;
    }
    let round = |v| bf16::from_f32(v).to_f32();
    let top = r.to_bits() & !0x7_ffff;
    // A five-bit high part leaves a small residual. Search neighboring
    // highs and adjustments to the residual and certify the result.
    for j in 0..3 {
        let high = f32::from_bits(top - (j << 19));
        for k in 0..4 {
            let low = (r - high) * (1.0 - k as f32 / 1024.0);
            let exact = (8..16).all(|mantissa| {
                let block = mantissa as f32 / 8.0;
                let a = round(block * high);
                let b = round(block * low);
                [1.0, 1.5].into_iter().all(|code| {
                    round((code * a + code * b) * ROUND_UP) == round((code * block) * r)
                })
            });
            if exact {
                return Some([high, low]);
            }
        }
    }
    None
}

/// Each worker reads independent expert matrices from the mapped checkpoint. Give it
/// those same expert slots on every chip, keeping each transfer image contiguous.
fn pack(source: &[&[u8]], shard: usize, run: usize, order: Order) -> Vec<u8> {
    const EXPERTS: usize = Count::SIZE / 8;
    let mut image = vec![0; Chips::SIZE * Count::SIZE * shard];
    let mut chips = image
        .chunks_exact_mut(Count::SIZE * shard)
        .map(|chip| chip.chunks_exact_mut(EXPERTS * shard))
        .collect::<Vec<_>>();
    std::thread::scope(|scope| {
        for group in source.chunks_exact(EXPERTS) {
            let parts = chips
                .iter_mut()
                .map(|chip| chip.next().expect("one slot per expert on each chip"))
                .collect::<Vec<_>>();
            scope.spawn(move || {
                for (chip, part) in parts.into_iter().enumerate() {
                    for (expert, bytes) in part.chunks_exact_mut(shard).zip(group) {
                        if matches!(order, Order::DownCodes) {
                            pack_down(expert, bytes, chip);
                            continue;
                        }
                        let rows = bytes.chunks_exact(run * Chips::SIZE);
                        for (to, from) in expert.chunks_exact_mut(run).zip(rows) {
                            let source = &from[chip * run..][..run];
                            if matches!(order, Order::GateScales) {
                                pack_scales(to, source);
                            } else {
                                to.copy_from_slice(source);
                            }
                        }
                    }
                }
            });
        }
    });
    image
}

/// The down gather sends a 768-byte strip to each of four neighboring
/// slices in turn, matching the transfer size of the gate and up gathers.
/// Each strip holds three rows of 512 packed FP4 columns per chip.
fn pack_down(to: &mut [u8], from: &[u8], chip: usize) {
    const WIDTH: usize = 512 / 2;
    for (row, source) in from.chunks_exact(WIDTH * Chips::SIZE).enumerate() {
        let band = row / 192 % 4;
        let strip = (row % 192) / 3;
        let index = (row / 768 * 64 + strip) * 4 + band;
        let at = (index * 3 + row % 3) * WIDTH;
        to[at..at + WIDTH].copy_from_slice(&source[chip * WIDTH..][..WIDTH]);
    }
}

/// A gate/up slice owns eight successive rows in one of four input
/// partitions. Pack directly into the upload image as [row tile, input
/// partition, row, block] so a scale gather reads one contiguous range.
fn pack_scales(to: &mut [u8], from: &[u8]) {
    const ROWS: usize = 8;
    const PARTS: usize = 4;
    const BLOCKS: usize = Groups::SIZE / ROWS;
    const WIDTH: usize = BLOCKS * PARTS;
    for (dst, src) in to
        .chunks_exact_mut(ROWS * WIDTH)
        .zip(from.chunks_exact(ROWS * WIDTH))
    {
        for (r, row) in src.chunks_exact(WIDTH).enumerate() {
            for (part, packet) in row.chunks_exact(BLOCKS).enumerate() {
                let at = (part * ROWS + r) * BLOCKS;
                dst[at..at + BLOCKS].copy_from_slice(packet);
            }
        }
    }
}
#[cfg(test)]
mod head_tests {
    use super::*;
    use furiosa_opt_kernels::{Module, tensor::axis::Rows};
    use head::Head;
    use safetensors::Dtype;

    #[device(chip = 4)]
    fn predict<R: AxisName>(
        device: &mut Device,
        head: &Head,
        input: &HbmTensor<bf16, Chips, m![R, Hidden]>,
    ) -> HbmTensor<i32, Chips, m![R]> {
        head.forward(device, input)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn greedy_selects_across_shards() {
        let mut device = furiosa_opt_kernels::tests::open(predict.topology());
        let mut checkpoint = Checkpoint::default();
        let mut matrix = vec![0u8; Vocabulary::SIZE * Hidden::SIZE * 2];
        let winners = [153599, 38400, 77001, 144];
        for (j, &t) in winners.iter().enumerate() {
            let pos = (t * Hidden::SIZE + j) * 2;
            matrix[pos..pos + 2].copy_from_slice(&bf16::from_f32(1.).to_bits().to_le_bytes());
        }
        let tie = (140000 * Hidden::SIZE + 3) * 2;
        matrix[tie..tie + 2].copy_from_slice(&bf16::from_f32(1.).to_bits().to_le_bytes());
        checkpoint
            .insert(
                "weight",
                Dtype::BF16,
                &[Vocabulary::SIZE, Hidden::SIZE],
                matrix,
            )
            .unwrap();
        let head = crate::checkpoint::to_hbm::<Head>(
            &checkpoint.load::<Head<Storage>>().unwrap(),
            &mut device,
        )
        .unwrap();
        drop(checkpoint);
        async fn run<R: AxisName>(device: &mut Device, head: &Head, expected: &[usize]) {
            let mut data = vec![bf16::from_f32(0.); R::SIZE * Hidden::SIZE];
            for i in 0..R::SIZE {
                data[i * Hidden::SIZE + i % 4] = bf16::from_f32(1.);
            }
            let x = HostTensor::<bf16, m![{ Chips }, R, Hidden]>::from_vec(data.repeat(4))
                .to_hbm::<Chips, m![R, Hidden]>(&mut device.pdma)
                .await
                .unwrap();
            let got = launch(predict, (&mut *device, head, &x))
                .await
                .unwrap()
                .to_host::<m![{ Chips }, R]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (i, t) in got.into_iter().enumerate() {
                assert_eq!(t as usize, expected[i % R::SIZE % 4]);
            }
        }
        run::<Rows<1>>(&mut device, &head, &winners).await;
        run::<Rows<4>>(&mut device, &head, &winners).await;
        run::<Rows<16>>(&mut device, &head, &winners).await;
        run::<Rows<128>>(&mut device, &head, &winners).await;
    }
}

#[cfg(test)]
mod embedding_tests {
    use crate::{Checkpoint, Storage};
    use furiosa_opt_kernels::models::decoder::exaone_moe::{Chips, Embeddings, Hidden, Tokens};
    use furiosa_opt_std::prelude::*;

    axes![Entries = 17, Samples = 4];

    #[device(chip = 4)]
    fn embed(
        device: &mut Device,
        embeddings: &Embeddings<Entries>,
        tokens: &Tokens<Samples>,
    ) -> HbmTensor<bf16, Chips, m![Samples, Hidden]> {
        embeddings.forward(device, tokens)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn embedding_reassembles_checkpoint_columns() -> Result<(), Box<dyn std::error::Error>> {
        use crate::Dtype;
        let values = (0..Entries::SIZE * Hidden::SIZE)
            .map(|at| bf16::from_f32((at % 251) as f32))
            .collect::<Vec<_>>();
        let mut source = Checkpoint::default();
        source.insert(
            "weight",
            Dtype::BF16,
            &[Entries::SIZE, Hidden::SIZE],
            bf16::to_buf(&values),
        )?;
        let mut device = furiosa_opt_kernels::tests::open(embed.topology());
        let embeddings = crate::checkpoint::to_hbm::<Embeddings<Entries>>(
            &source.load::<Embeddings<Entries, Storage>>()?,
            &mut device,
        )?;
        let ids = [16, 0, 11, 0];
        let tokens: Tokens<Samples> =
            HostTensor::<i32, m![{ Chips }, Samples]>::from_vec(ids.repeat(Chips::SIZE))
                .to_hbm(&mut device.pdma)
                .await?;
        let output = launch(embed, (&mut device, &embeddings, &tokens))
            .await?
            .to_host::<m![{ Chips }, Samples, Hidden]>(&mut device.pdma)
            .await?
            .into_vec();
        for (at, row) in output.chunks_exact(Hidden::SIZE).enumerate() {
            let start = ids[at % Samples::SIZE] as usize * Hidden::SIZE;
            assert_eq!(row, &values[start..start + Hidden::SIZE]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![Small = 16];

    /// A single stored expert has distinct values for every shard, row and scale. Recovering the
    /// original byte at each coordinate checks shard orientation and the packed nibble order.
    #[test]
    fn shards_preserve_expert_coordinates() {
        let mut source = Checkpoint::default();
        for expert in 0..Count::SIZE {
            for (projection, rows, cols) in [("up_proj", 64, 16), ("down_proj", 16, 64)] {
                for (leaf, dtype, width) in [
                    ("weight_packed", Dtype::U8, cols / 2),
                    ("weight_scale", Dtype::F8_E4M3, cols / 16),
                ] {
                    let data = (0..rows * width)
                        .map(|i| (i * 37 + i / 11 + expert * 73) as u8)
                        .collect();
                    source
                        .insert(
                            &format!("{expert}.{projection}.{leaf}"),
                            dtype,
                            &[rows, width],
                            data,
                        )
                        .unwrap();
                }
                source
                    .insert(
                        &format!("{expert}.{projection}.weight_global_scale"),
                        Dtype::F32,
                        &[1],
                        ((expert + 1) as f32).to_le_bytes().to_vec(),
                    )
                    .unwrap();
            }
        }
        let mut cx = Loader::new(&source);
        cx.strict(|cx| {
            for (projection, split) in [("up_proj", Split::Output), ("down_proj", Split::Input)] {
                let (codes, scales, reciprocal) = inspect::<Small, Small>(cx, projection, split)?;
                let codes = codes.bytes();
                let scales = scales.bytes();
                for expert in 0..Count::SIZE {
                    assert_eq!(reciprocal[expert], 1.0 / (expert + 1) as f32);
                    for (leaf, data, width) in
                        [("weight_packed", &codes, 8), ("weight_scale", &scales, 1)]
                    {
                        let tensor = source
                            .get(&format!("{expert}.{projection}.{leaf}"))
                            .unwrap();
                        for (at, &byte) in tensor.data().iter().enumerate() {
                            let row = at / tensor.shape()[1];
                            let column = at % tensor.shape()[1];
                            let chip = row / Small::SIZE + column / width;
                            let local_row =
                                (chip * Count::SIZE + expert) * Small::SIZE + row % Small::SIZE;
                            assert_eq!(data[local_row * width + column % width], byte);
                        }
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn refuses_incompatible_expert_storage() {
        let mut source = Checkpoint::default();
        source
            .insert(
                "0.down_proj.weight_packed",
                Dtype::U8,
                &[64, 8],
                vec![0; 512],
            )
            .unwrap();
        let error = inspect::<Small, Small>(&mut Loader::new(&source), "down_proj", Split::Input)
            .err()
            .unwrap();
        assert!(matches!(error, LoadError::InvalidData { name, reason }
            if name == "0.down_proj.weight_packed" && reason.contains("expected U8 [16, 32]")));
        source.remove("0.down_proj.weight_packed");
        let error = inspect::<Small, Small>(&mut Loader::new(&source), "down_proj", Split::Input)
            .err()
            .unwrap();
        assert!(matches!(error, LoadError::Missing(names) if names.len() == 3 * Count::SIZE));
    }

    #[test]
    fn refuses_invalid_expert_tensors() {
        let read = |source: &Checkpoint| source.load::<Experts<Small, Storage>>().err().unwrap();
        let missing = read(&Checkpoint::default());
        assert!(matches!(missing, LoadError::Missing(names) if names.len() == 128 * 3 * 3));
        for (leaf, dtype, shape, bytes, reason) in [
            (
                "weight_packed",
                Dtype::I8,
                &[2048, 8][..],
                vec![0; 2048 * 8],
                "expected U8 [2048, 8]",
            ),
            (
                "weight_scale",
                Dtype::F8_E4M3,
                &[128, 16][..],
                vec![0; 2048],
                "expected F8_E4M3 [2048, 1]",
            ),
            (
                "weight_global_scale",
                Dtype::F32,
                &[1][..],
                0f32.to_le_bytes().to_vec(),
                "finite and positive",
            ),
            (
                "weight_global_scale",
                Dtype::F32,
                &[1][..],
                f32::NAN.to_le_bytes().to_vec(),
                "finite and positive",
            ),
        ] {
            let mut source = Checkpoint::default();
            let key = format!("0.gate_proj.{leaf}");
            source.insert(&key, dtype, shape, bytes).unwrap();
            let error = read(&source);
            assert!(
                matches!(&error, LoadError::InvalidData { name, reason: why }
                if *name == key && why.contains(reason)),
                "{error}"
            );
        }
    }
}
