//! [`Load`] implementations for the denoiser, its embeddings, and its tied heads.

use furiosa_opt_kernels::models::diffusion::minimax_h3::block::mapping::{
    AdalnLayout, Chip, DownLayout, FullMod, Head as HeadWidth, HeadNormLayout, NormLayout,
    OutLayout, QkvLayout, TimeFeatures, UpLayout, Width,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::block::{BlockWeights, bounds_scores};
use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::{Model, PairedHead, TiedHeads};
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Embeddings;
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{Attended, Expanded};
use furiosa_opt_kernels::modules::diffusion::Head;
use furiosa_opt_kernels::tensor::live::Rows;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;

use super::images;
use crate::Error;
use crate::checkpoint::load::{HostReader, RawReader, Target};
use crate::checkpoint::loader::Reader;
use crate::checkpoint::{Children, Load, Loader};

impl<E: Load, R: Load, B: Load, H: Load> Load for Model<E, R, B, H> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(&[("refiner", "token_refiner")], Self::build)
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

// BlockWeights

/// Features of a block's joined query, key and value rows, and of its joined gate and up ones.
type Joined = Rows<{ 3 * Attended::SIZE }>;
type Gated = Rows<{ 2 * Expanded::SIZE }>;

/// A leaf in the layout `E` its kernel reads.
type Packed<E> = HostReader<bf16, m![{ Chip }, { E }]>;
type Image<E> = HostTensor<bf16, m![{ Chip }, { E }]>;

/// The BF16 values of the tensor `S` stored as `name`.
fn stored<S: M + 'static>(loader: &mut Loader<'_>, name: &str) -> Result<RawReader<bf16>, Error> {
    let values = loader.field(name, name, |l| l.host::<bf16, S, S>())?;
    Ok(values.map(HostTensor::into_vec))
}

/// A leaf that `pack` lays the stored `S` out as.
fn packed<S: M + 'static, E: M + 'static, T: Target<Packed<E>>>(
    loader: &mut Loader<'_>,
    name: &str,
    pack: fn(&[bf16]) -> Image<E>,
) -> Result<T, Error> {
    loader.leaf(|l| Ok(stored::<S>(l, name)?.map(move |values| pack(&values))))
}

/// A leaf that `pack` lays the stored `A` and `B` out as, refused together when either is absent.
fn joined<A: M + 'static, B: M + 'static, E: M + 'static, T: Target<Packed<E>>>(
    loader: &mut Loader<'_>,
    [first, second]: [&str; 2],
    pack: fn(&[bf16], &[bf16]) -> Image<E>,
) -> Result<T, Error> {
    loader.leaf(|l| {
        let mut children = Children::default();
        let first = children.ask(stored::<A>(l, first))?;
        let second = children.ask(stored::<B>(l, second))?;
        let (first, second) = children.node(first.zip(second))?;
        Ok(Reader::new(move || {
            Ok(pack(&first.read()?, &second.read()?))
        }))
    })
}

/// The gains of the query and the key norm, and whether they bound the scores.
fn head_norms<G: Target<Packed<HeadNormLayout>>, B: Target<HostReader<i32, m![{ Chip }, 1]>>>(
    loader: &mut Loader<'_>,
) -> Result<(G, B), Error> {
    loader.leaf(|l| {
        let mut children = Children::default();
        let query = children.ask(stored::<m![HeadWidth]>(l, "attn.q_norm.weight"))?;
        let key = children.ask(stored::<m![HeadWidth]>(l, "attn.k_norm.weight"))?;
        let (query, key) = children.node(query.zip(key))?;
        let (gains, bounded) = ((query.clone(), key.clone()), (query, key));
        Ok((
            Reader::new(move || Ok(images::pack_head_norms(&gains.0.read()?, &gains.1.read()?))),
            Reader::new(move || {
                let bounded = bounds_scores(&bounded.0.read()?, &bounded.1.read()?);
                Ok(HostTensor::from_vec(vec![i32::from(bounded); Chip::SIZE]))
            }),
        ))
    })
}

/// The halves of the stored `S`, each a leaf that `pack` lays out.
fn halves<S: M + 'static, E: M + 'static, T: Target<Packed<E>>>(
    loader: &mut Loader<'_>,
    name: &str,
    pack: fn(&[bf16], usize) -> Image<E>,
) -> Result<[T; 2], Error> {
    let (first, second) = loader.leaf(|l| {
        let values = stored::<S>(l, name)?;
        let half = |half| values.clone().map(move |values| pack(&values, half));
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
    X::Tensor<bf16, Chip, UpLayout>: Target<Packed<UpLayout>>,
    X::Tensor<bf16, Chip, DownLayout>: Target<Packed<DownLayout>>,
    X::Tensor<i32, Chip, m![1]>: Target<HostReader<i32, m![{ Chip }, 1]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let adaln = children.ask(joined::<m![FullMod, TimeFeatures], m![FullMod], _, _>(
                l,
                ["adaln_proj.linear.weight", "adaln_proj.linear.bias"],
                images::pack_adaln,
            ))?;
            let norm1 = children.ask(packed::<m![Width], _, _>(
                l,
                "norm1.weight",
                images::pack_norm,
            ))?;
            let qkv_proj = children.ask(packed::<m![Joined, Width], _, _>(
                l,
                "attn.qkv_proj.weight",
                images::pack_qkv,
            ))?;
            let head_norms = children.ask(head_norms(l))?;
            let out_proj = children.ask(packed::<m![Width, Attended], _, _>(
                l,
                "attn.out_proj.weight",
                images::pack_out,
            ))?;
            let norm2 = children.ask(packed::<m![Width], _, _>(
                l,
                "norm2.weight",
                images::pack_norm,
            ))?;
            let up = "mlp.fc1.weight";
            let gate_proj =
                children.ask(halves::<m![Gated, Width], _, _>(l, up, images::pack_gate))?;
            let up_proj = children.ask(halves::<m![Gated, Width], _, _>(l, up, images::pack_up))?;
            let down_proj = children.ask(halves::<m![Width, Expanded], _, _>(
                l,
                "mlp.fc2.weight",
                images::pack_down,
            ))?;
            let attention = adaln.zip(norm1).zip(qkv_proj.zip(head_norms).zip(out_proj));
            let mlp = norm2.zip(gate_proj.zip(up_proj).zip(down_proj));
            children.node(attention.zip(mlp)).map(
                |(
                    ((adaln, norm1), ((qkv_proj, (qk_norm, bounded)), out_proj)),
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
                    bounded,
                },
            )
        })
    }
}

impl<Text: Load, Video: Load, Audio: Load, Time: Load> Load
    for Embeddings<Text, Video, Audio, Time>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[
                ("text", "condition_proj"),
                ("video", "video_patch_proj"),
                ("audio", "audio_patch_proj"),
                ("time", "time_embedder"),
            ],
            Self::build,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use furiosa_opt_kernels::models::diffusion::minimax_h3::block::BlockWeights;

    use crate::checkpoint::{Storage, View, load_at};
    use crate::tensor::Tensor;
    use crate::{Dtype, Error, host};

    /// A joint block reads its ten stored tensors and no other; it names every absent one, and
    /// refuses a tensor of another shape.
    #[test]
    fn a_joint_block_takes_the_tensors_its_checkpoint_stores() {
        let stored: [(&str, &[usize]); 10] = [
            ("adaln_proj.linear.weight", &[96768, 2688]),
            ("adaln_proj.linear.bias", &[96768]),
            ("norm1.weight", &[5376]),
            ("norm2.weight", &[5376]),
            ("attn.qkv_proj.weight", &[3 * 7168, 5376]),
            ("attn.q_norm.weight", &[128]),
            ("attn.k_norm.weight", &[128]),
            ("attn.out_proj.weight", &[5376, 7168]),
            ("mlp.fc1.weight", &[2 * 14336, 5376]),
            ("mlp.fc2.weight", &[5376, 14336]),
        ];
        // Zeros no load reads: a lazy leaf reads its tensor only when a later stage takes it.
        let zeros = |shape: &[usize]| {
            let bytes = vec![0; Dtype::Bf16.size() * shape.iter().product::<usize>()];
            Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), Dtype::Bf16).unwrap()
        };
        let tensors: BTreeMap<_, _> = stored
            .into_iter()
            .map(|(name, shape)| (format!("blocks.0.{name}"), zeros(shape)))
            .collect();
        let load = |tensors: &BTreeMap<String, Tensor<host::Storage>>| {
            load_at::<BlockWeights<Storage>>(View::from_tensors(tensors), "blocks.0").map(drop)
        };
        load(&tensors).unwrap();

        let mut partial = tensors.clone();
        partial.retain(|name, _| !name.contains("norm"));
        let Err(Error::Missing(mut absent)) = load(&partial) else {
            panic!("a block without its norms loads");
        };
        absent.sort();
        let norms = ["attn.k_norm", "attn.q_norm", "norm1", "norm2"];
        assert_eq!(absent, norms.map(|norm| format!("blocks.0.{norm}.weight")));

        let mut turned = tensors;
        let down = "blocks.0.mlp.fc2.weight".to_owned();
        turned.insert(down, zeros(&[14336, 5376]));
        assert!(matches!(load(&turned), Err(Error::InvalidData { .. })));
    }
}
