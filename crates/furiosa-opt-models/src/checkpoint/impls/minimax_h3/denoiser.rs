//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! denoiser, embedding, transformer, and text projection wrappers.

use std::borrow::Cow;
use std::sync::Arc;

use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::{Model, TiedHeads, WithSpans};
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Embeddings;
use furiosa_opt_kernels::models::diffusion::minimax_h3::joint_v2::mapping::{
    AdalnLayout, Chip, DownLayout, FullMod, Head, HeadNormLayout, NormLayout, OutLayout, QkvLayout,
    TimeFeatures, UpLayout, Width,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::joint_v2::{BlockWeights, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::text::{
    BlockedHeadProjection, DeferredQkv,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    LiveNormalizedQkv, Prefix, RefinerBlock, RefinerStack, Unpositioned, UnrolledRange,
};
use furiosa_opt_kernels::modules::diffusion::PairedHead;
use furiosa_opt_kernels::modules::generic::Named;
use furiosa_opt_kernels::tensor::mapping::Reshape;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::view::StoredEntry;
use crate::checkpoint::{Checkpoint, Children, Load, Loader};
use crate::tensor::{Lazy, Source};

parameters! {
    Model<E, R, B, H> {
        embeddings: E = "",
        refiner: R = "token_refiner",
        blocks: B,
        heads: H = "",
    }
}

// TiedHeads

impl<V: Load, A: Load> Load for TiedHeads<Named<"final_layer", PairedHead<V, A>>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("final_layer", "final_layer", |l| {
                // Both heads read these checkpoint subtrees at the same physical prefix.
                l.ties(&["adaln_proj.linear", "norm"], |l| {
                    let mut children = Children::default();
                    let video = children.ask(l.field("video", "", V::load))?;
                    let audio = children.ask(l.tied("audio", "", "", A::load))?;
                    children
                        .node(video.zip(audio))
                        .map(|(video, audio)| Self(Named(PairedHead { video, audio })))
                })
            })
        })
    }
}

leaves! {
    TiedHeads<T> { 0 as "": T }
}

// BlockWeights

const ATTENDED: usize = 7168;
const INTERMEDIATE: usize = 14336;

/// A joint block's tensors as its checkpoint stores them, `[outputs, inputs]`.
const STORED: [(&str, &[usize]); 10] = [
    (
        "adaln_proj.linear.weight",
        &[FullMod::SIZE, TimeFeatures::SIZE],
    ),
    ("adaln_proj.linear.bias", &[FullMod::SIZE]),
    ("norm1.weight", &[Width::SIZE]),
    ("norm2.weight", &[Width::SIZE]),
    ("attn.qkv_proj.weight", &[3 * ATTENDED, Width::SIZE]),
    ("attn.q_norm.weight", &[Head::SIZE]),
    ("attn.k_norm.weight", &[Head::SIZE]),
    ("attn.out_proj.weight", &[Width::SIZE, ATTENDED]),
    ("mlp.fc1.weight", &[2 * INTERMEDIATE, Width::SIZE]),
    ("mlp.fc2.weight", &[Width::SIZE, INTERMEDIATE]),
];

/// A stored BF16 tensor, read when a leaf that takes from it is packed.
struct Stored {
    name: String,
    entry: Box<dyn StoredEntry>,
}

impl Stored {
    fn find(loader: &mut Loader<'_>, shape: &[usize]) -> Result<Arc<Self>, Error> {
        let (name, (dtype, stored)) = loader.header()?;
        Checkpoint::admit_bf16(dtype, &name)?;
        if stored != shape {
            return Err(Error::InvalidData {
                name,
                reason: format!("expected shape {shape:?}, stored as {stored:?}"),
            });
        }
        let entry = loader.stored(&name);
        Ok(Arc::new(Self { name, entry }))
    }

    fn read<T>(&self, take: impl FnOnce(&[bf16]) -> T) -> Result<T, Error> {
        let view = self.entry.view(&self.name)?;
        let bytes = Checkpoint::bf16(&view, &self.name)?;
        // SAFETY: every bit pattern is a BF16, a transparent `u16`.
        let values = match unsafe { bytes.align_to::<bf16>() } {
            ([], values, []) => Cow::Borrowed(values),
            _ => Cow::Owned(
                bytes
                    .chunks_exact(2)
                    .map(|bits| bf16::from_bits(u16::from_le_bytes([bits[0], bits[1]])))
                    .collect(),
            ),
        };
        Ok(take(&values))
    }

    /// The leaf that `pack` lays this tensor out as.
    fn leaf<E: M + 'static>(
        self: &Arc<Self>,
        pack: impl Fn(&[bf16]) -> HostTensor<bf16, m![{ Chip }, { E }]> + Send + Sync + 'static,
    ) -> Source<bf16, Chip, E> {
        let stored = Arc::clone(self);
        Source::new(move || stored.read(&pack))
    }
}

/// Every leaf is packed from the mapped checkpoint on its own, when a later stage takes it.
impl Load for BlockWeights<Lazy> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let stored = STORED
                .iter()
                .map(|(name, shape)| children.ask(l.field(name, name, |l| Stored::find(l, shape))))
                .collect::<Result<Vec<_>, _>>()?;
            let stored = children.node(stored.into_iter().collect::<Option<Vec<_>>>())?;
            let [
                adaln,
                bias,
                norm1,
                norm2,
                qkv,
                q_norm,
                k_norm,
                out_proj,
                fc1,
                fc2,
            ] = <[Arc<Stored>; STORED.len()]>::try_from(stored)
                .ok()
                .expect("one tensor per name");
            Ok(Self {
                adaln: Source::new(move || {
                    bias.read(|bias| adaln.read(|weight| host::pack_adaln(weight, bias)))?
                }),
                norm1: norm1.leaf(host::pack_norm),
                qkv_proj: qkv.leaf(host::pack_qkv),
                qk_norm: Source::new(move || {
                    q_norm.read(|query| k_norm.read(|key| host::pack_head_norms(query, key)))?
                }),
                out_proj: out_proj.leaf(host::pack_out),
                norm2: norm2.leaf(host::pack_norm),
                gate_proj: [0, 1].map(|half| fc1.leaf(move |weight| host::pack_gate(weight, half))),
                up_proj: [0, 1].map(|half| fc1.leaf(move |weight| host::pack_up(weight, half))),
                down_proj: [0, 1].map(|half| fc2.leaf(move |weight| host::pack_down(weight, half))),
            })
        })
    }
}

leaves! {
    [] BlockWeights<Hbm>;
    In<X> = BlockWeights<X>;
    {
        adaln: HbmTensor<bf16, Chip, AdalnLayout>,
        norm1: HbmTensor<bf16, Chip, NormLayout>,
        qkv_proj: HbmTensor<bf16, Chip, QkvLayout>,
        qk_norm: HbmTensor<bf16, Chip, HeadNormLayout>,
        out_proj: HbmTensor<bf16, Chip, OutLayout>,
        norm2: HbmTensor<bf16, Chip, NormLayout>,
        gate_proj: [HbmTensor<bf16, Chip, UpLayout>; 2],
        up_proj: [HbmTensor<bf16, Chip, UpLayout>; 2],
        down_proj: [HbmTensor<bf16, Chip, DownLayout>; 2],
    }
}

parameters! {
    WithSpans<M> { 0 as "": M = "" }
}

parameters! {
    Embeddings<Text, Video, Audio, Time> {
        text: Text = "condition_proj",
        video: Video = "video_patch_proj",
        audio: Audio = "audio_patch_proj",
        time: Time = "time_embedder",
    }
}

parameters! {
    LiveNormalizedQkv<M> { 0 as "": M = "" }
}

parameters! {
    RefinerStack<Blocks, FinalNorm> { 0: Blocks = "", 1: FinalNorm = "" }
}

parameters! {
    RefinerBlock<Attention, FeedForward, Norm, Add> {
        norm1: Norm,
        attn: Attention,
        attention_add: Add = "",
        norm2: Norm,
        mlp: FeedForward,
        mlp_add: Add = "",
    }
}

parameters! {
    Unpositioned<Qkv> { 0 as "": Qkv = "" }
}

parameters! {
    UnrolledRange => Self,
}

parameters! {
    Prefix<M> { 0 as "": M = "" }
}

parameters! {
    [Projection; View] BlockedHeadProjection<Projection, View>;
    In<X> = BlockedHeadProjection<Projection::In<X>, View>;
    { projection: Projection = ""; reshape: Reshape::new() }
}

parameters! {
    DeferredQkv<Qkv> { 0 as "": Qkv = "" }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use furiosa_opt_kernels::models::diffusion::minimax_h3::joint_v2::BlockWeights;

    use super::STORED;
    use crate::checkpoint::{View, load_at};
    use crate::tensor::{Lazy, TensorMeta};
    use crate::{Dtype, Error};

    /// A joint block reads its ten stored tensors and no other; it names every absent one, and
    /// refuses a tensor of another shape.
    #[test]
    fn a_joint_block_takes_the_tensors_its_checkpoint_stores() {
        let headers: BTreeMap<String, TensorMeta> = STORED
            .iter()
            .map(|(name, shape)| {
                let meta = TensorMeta {
                    dtype: Dtype::Bf16,
                    shape: shape.to_vec(),
                };
                (format!("blocks.0.{name}"), meta)
            })
            .collect();
        let load = |headers: &BTreeMap<String, TensorMeta>| {
            load_at::<BlockWeights<Lazy>>(View::from_tensors(headers), "blocks.0").map(drop)
        };
        load(&headers).unwrap();

        let mut partial = headers.clone();
        partial.retain(|name, _| !name.contains("norm"));
        let Err(Error::Missing(mut absent)) = load(&partial) else {
            panic!("a block without its norms loads");
        };
        absent.sort();
        let norms = ["attn.k_norm", "attn.q_norm", "norm1", "norm2"];
        assert_eq!(absent, norms.map(|norm| format!("blocks.0.{norm}.weight")));

        let mut turned = headers;
        turned
            .get_mut("blocks.0.mlp.fc2.weight")
            .unwrap()
            .shape
            .reverse();
        assert!(matches!(load(&turned), Err(Error::InvalidData { .. })));
    }
}
