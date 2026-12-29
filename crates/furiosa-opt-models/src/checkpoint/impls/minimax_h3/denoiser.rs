//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! denoiser, embedding, transformer, and text projection wrappers.

use std::borrow::Cow;
use std::sync::Arc;

use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::{Model, TiedHeads};
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Embeddings;
use furiosa_opt_kernels::models::diffusion::minimax_h3::joint::mapping::{
    self, AdalnLayout, Chip, DownLayout, FullMod, HeadNormLayout, NormLayout, OutLayout, QkvLayout,
    TimeFeatures, UpLayout, Width,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::joint::{BlockWeights, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::text::{
    BlockedHeadProjection, DeferredQkv,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    RefinerBlock, RefinerStack, Unpositioned,
};
use furiosa_opt_kernels::modules::diffusion::{Head, PairedHead};
use furiosa_opt_kernels::tensor::mapping::Reshape;
use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;

use super::super::{HostReader, Target, load_host, load_pair};
use crate::Error;
use crate::checkpoint::view::StoredEntry;
use crate::checkpoint::{Checkpoint, Children, Load, Loader};

parameters! {
    Model<E, R, B, H> {
        embeddings: E = "",
        refiner: R = "token_refiner",
        blocks: B,
        heads: H = "",
    }
}

// TiedHeads

fn head<Modulation: Load, Norm: Load, Projection: Load>(
    loader: &mut Loader<'_>,
    projection: &str,
) -> Result<Head<Modulation, Norm, Projection>, Error> {
    let mut children = Children::default();
    let modulation =
        children.ask(loader.field("modulation", "adaln_proj.linear", Modulation::load))?;
    let norm = children.ask(loader.field("norm", "norm", Norm::load))?;
    let projection = children.ask(loader.field("projection", projection, Projection::load))?;
    children
        .node(modulation.zip(norm).zip(projection))
        .map(|((modulation, norm), projection)| Head {
            modulation,
            norm,
            projection,
        })
}

impl<VM: Load, VN: Load, VP: Load, AM: Load, AN: Load, AP: Load> Load
    for TiedHeads<PairedHead<Head<VM, VN, VP>, Head<AM, AN, AP>>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("final_layer", "final_layer", |l| {
                // Both heads read these checkpoint subtrees at the same physical prefix.
                l.ties(&["adaln_proj.linear", "norm"], |l| {
                    let mut children = Children::default();
                    let video = children.ask(l.field("video", "", |l| head(l, "video_out")))?;
                    let audio = children.ask(l.tied("audio", "", "", |l| head(l, "audio_out")))?;
                    children
                        .node(video.zip(audio))
                        .map(|(video, audio)| Self(PairedHead { video, audio }))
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

/// A leaf in the layout `E` its kernel reads.
type Packed<E> = HostReader<bf16, m![{ Chip }, { E }]>;

/// A stored BF16 tensor, read when a leaf that takes from it is packed.
struct Stored {
    name: String,
    entry: Box<dyn StoredEntry>,
}

impl Stored {
    /// The tensor `[outputs, inputs]` stored as `segment` below the current name.
    fn find(loader: &mut Loader<'_>, segment: &str, shape: &[usize]) -> Result<Arc<Self>, Error> {
        let header = loader.field(segment, segment, |l| l.header());
        let (name, (dtype, stored)) = header?;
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
    ) -> Packed<E> {
        let stored = Arc::clone(self);
        Arc::new(move || stored.read(&pack))
    }
}

/// Two stored tensors that one leaf holds, refused together when either is absent.
fn both(
    loader: &mut Loader<'_>,
    [first, second]: [(&str, &[usize]); 2],
) -> Result<[Arc<Stored>; 2], Error> {
    let mut children = Children::default();
    let first = children.ask(Stored::find(loader, first.0, first.1))?;
    let second = children.ask(Stored::find(loader, second.0, second.1))?;
    let (first, second) = children.node(first.zip(second))?;
    Ok([first, second])
}

/// The halves of the tensor stored as `segment`, each a leaf that `pack` lays out.
fn halves<X: Memory, E: M + 'static>(
    loader: &mut Loader<'_>,
    segment: &str,
    shape: &[usize],
    pack: fn(&[bf16], usize) -> HostTensor<bf16, m![{ Chip }, { E }]>,
) -> Result<[X::Tensor<bf16, Chip, E>; 2], Error>
where
    (X::Tensor<bf16, Chip, E>, X::Tensor<bf16, Chip, E>): Target<(Packed<E>, Packed<E>)>,
{
    let (first, second) = load_pair(loader, |l| {
        let stored = Stored::find(l, segment, shape)?;
        let half = |half| stored.leaf(move |weight| pack(weight, half));
        Ok((half(0), half(1)))
    })?;
    Ok([first, second])
}

/// Every leaf is packed from the checkpoint on its own, when a later stage takes it.
impl<X: Memory> Load for BlockWeights<X>
where
    X::Tensor<bf16, Chip, AdalnLayout>: Target<Packed<AdalnLayout>>,
    X::Tensor<bf16, Chip, NormLayout>: Target<Packed<NormLayout>>,
    X::Tensor<bf16, Chip, QkvLayout>: Target<Packed<QkvLayout>>,
    X::Tensor<bf16, Chip, HeadNormLayout>: Target<Packed<HeadNormLayout>>,
    X::Tensor<bf16, Chip, OutLayout>: Target<Packed<OutLayout>>,
    (
        X::Tensor<bf16, Chip, UpLayout>,
        X::Tensor<bf16, Chip, UpLayout>,
    ): Target<(Packed<UpLayout>, Packed<UpLayout>)>,
    (
        X::Tensor<bf16, Chip, DownLayout>,
        X::Tensor<bf16, Chip, DownLayout>,
    ): Target<(Packed<DownLayout>, Packed<DownLayout>)>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let adaln = children.ask(load_host(l, |l| {
                let weight: &[usize] = &[FullMod::SIZE, TimeFeatures::SIZE];
                let [weight, bias] = both(
                    l,
                    [
                        ("adaln_proj.linear.weight", weight),
                        ("adaln_proj.linear.bias", &[FullMod::SIZE]),
                    ],
                )?;
                Ok(Arc::new(move || {
                    bias.read(|bias| weight.read(|weight| host::pack_adaln(weight, bias)))?
                }))
            }))?;
            let mut norm = |name| {
                children.ask(load_host(l, |l| {
                    Ok(Stored::find(l, name, &[Width::SIZE])?.leaf(host::pack_norm))
                }))
            };
            let norm1 = norm("norm1.weight")?;
            let norm2 = norm("norm2.weight")?;
            let qkv_proj = children.ask(load_host(l, |l| {
                let shape = [3 * ATTENDED, Width::SIZE];
                Ok(Stored::find(l, "attn.qkv_proj.weight", &shape)?.leaf(host::pack_qkv))
            }))?;
            let qk_norm = children.ask(load_host(l, |l| {
                let gain: &[usize] = &[mapping::Head::SIZE];
                let names = ["attn.q_norm.weight", "attn.k_norm.weight"];
                let [query, key] = both(l, names.map(|name| (name, gain)))?;
                Ok(Arc::new(move || {
                    query.read(|query| key.read(|key| host::pack_head_norms(query, key)))?
                }))
            }))?;
            let out_proj = children.ask(load_host(l, |l| {
                let shape = [Width::SIZE, ATTENDED];
                Ok(Stored::find(l, "attn.out_proj.weight", &shape)?.leaf(host::pack_out))
            }))?;
            let fc1 = [2 * INTERMEDIATE, Width::SIZE];
            let gate_proj =
                children.ask(halves::<X, _>(l, "mlp.fc1.weight", &fc1, host::pack_gate))?;
            let up_proj = children.ask(halves::<X, _>(l, "mlp.fc1.weight", &fc1, host::pack_up))?;
            let fc2 = [Width::SIZE, INTERMEDIATE];
            let down_proj =
                children.ask(halves::<X, _>(l, "mlp.fc2.weight", &fc2, host::pack_down))?;
            let attention = adaln.zip(norm1).zip(qkv_proj.zip(qk_norm).zip(out_proj));
            let mlp = norm2.zip(gate_proj.zip(up_proj).zip(down_proj));
            children.node(attention.zip(mlp)).map(
                |(
                    ((adaln, norm1), ((qkv_proj, qk_norm), out_proj)),
                    (norm2, ((gate_proj, up_proj), down_proj)),
                )| Self {
                    adaln,
                    norm1,
                    qkv_proj,
                    qk_norm,
                    out_proj,
                    norm2,
                    gate_proj,
                    up_proj,
                    down_proj,
                },
            )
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
    Embeddings<Text, Video, Audio, Time> {
        text: Text = "condition_proj",
        video: Video = "video_patch_proj",
        audio: Audio = "audio_patch_proj",
        time: Time = "time_embedder",
    }
}

parameters! {
    RefinerStack<Blocks, FinalNorm> { 0: Blocks = "blocks", 1: FinalNorm = "final_norm" }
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
    [Projection; View] BlockedHeadProjection<Projection, View>;
    In<Space> = BlockedHeadProjection<Projection::In<Space>, View>;
    { projection: Projection = ""; reshape: Reshape::new() }
}

parameters! {
    DeferredQkv<Qkv> { 0 as "": Qkv = "" }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use furiosa_opt_kernels::models::diffusion::minimax_h3::joint::BlockWeights;

    use super::{ATTENDED, INTERMEDIATE};
    use crate::checkpoint::{View, load_at};
    use crate::tensor::{Lazy, TensorMeta};
    use crate::{Dtype, Error};

    /// A joint block reads its ten stored tensors and no other; it names every absent one, and
    /// refuses a tensor of another shape.
    #[test]
    fn a_joint_block_takes_the_tensors_its_checkpoint_stores() {
        let stored: [(&str, &[usize]); 10] = [
            ("adaln_proj.linear.weight", &[96768, 2688]),
            ("adaln_proj.linear.bias", &[96768]),
            ("norm1.weight", &[5376]),
            ("norm2.weight", &[5376]),
            ("attn.qkv_proj.weight", &[3 * ATTENDED, 5376]),
            ("attn.q_norm.weight", &[128]),
            ("attn.k_norm.weight", &[128]),
            ("attn.out_proj.weight", &[5376, ATTENDED]),
            ("mlp.fc1.weight", &[2 * INTERMEDIATE, 5376]),
            ("mlp.fc2.weight", &[5376, INTERMEDIATE]),
        ];
        let headers: BTreeMap<String, TensorMeta> = stored
            .into_iter()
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
