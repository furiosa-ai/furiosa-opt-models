//! [`Load`] implementations for the denoiser: its joint blocks, tied heads and split projections.

use crate::Error;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader, TensorView, split};
use crate::tensor::host;
use furiosa_opt_kernels::models::diffusion::Head;
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::block::{
    AdalnLayout, BlockWeights, Chip, ChipAxis, DownLayout, FullMod, Head as HeadWidth,
    HeadNormLayout, OutLayout, QkvLayout, Time, TimeFeatures, UpLayout, Width, bounds_scores,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::split::{
    Embedding, Frequency, Precise, Sides, Stacked, TimeEmbedding,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    Attended, Expanded, Heads, JointWeight, PairedHead, TiedHeads,
};
use furiosa_opt_kernels::modules::linear::{Joint, Linear};
use furiosa_opt_kernels::modules::rotary::Rotary;
use furiosa_opt_kernels::tensor::Weight;
use furiosa_opt_kernels::tensor::live::Rows;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use std::marker::PhantomData;

/// Projects every row on each chip, so each takes all heads.
impl<
    In: AxisName,
    W: AxisName,
    Chips: M + 'static,
    Element: M + 'static,
    H: AxisName,
    Rotated: AxisName,
> Load for JointWeight<Weight<In, Joint<W>, Chips, Source<bf16, Chips, Element>>, H, Rotated>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.beside("qkv_proj.weight", |l| {
                l.leaf(|l| {
                    const {
                        assert!(W::SIZE > 0 && In::SIZE > 0 && W::SIZE.is_multiple_of(H::SIZE))
                    };
                    let rows = Joint::<W>::SIZE;
                    let (name, dtype) = l.expect_shape(&[rows, In::SIZE])?;
                    TensorView::admit_bf16(dtype, &name)?;
                    let stored = l.stored(&name);
                    Ok(Reader::new(move || {
                        let view = stored.view();
                        let data = view.bf16(&name)?;
                        let src: &[u8] = &data;
                        let (count, row) = (W::SIZE / H::SIZE, In::SIZE * size_of::<bf16>());
                        let mut joint = vec![0_u8; rows * row];
                        for head in 0..count {
                            for part in 0..3 {
                                for dim in 0..H::SIZE {
                                    let to = match part {
                                        2 => dim,
                                        _ => Rotary::<H, Rotated>::paired(dim),
                                    };
                                    let from = ((head * 3 + part) * H::SIZE + dim) * row;
                                    let at = ((part * count + head) * H::SIZE + to) * row;
                                    joint[at..][..row].copy_from_slice(&src[from..][..row]);
                                }
                            }
                        }
                        let joint = joint.repeat(Chips::SIZE);
                        TensorView::typed::<bf16, m![{ Chips }, { m![{ Symbol<Joint<W>> }, In] }]>(
                            HostBuffer::from_vec(joint),
                            &name,
                        )
                    }))
                })
            })
            .map(|joint| Self::new(Weight::new(joint)))
        })
    }
}

// TiedHeads

fn head<Modulation: Load, Norm: Load, Projection: Load>(
    loader: &mut Loader<'_>,
    projection: &str,
) -> Result<Head<Modulation, Norm, Projection>, Error> {
    let mut children = Children::default();
    let modulation = children.ask(loader.field("adaln_proj.linear", Modulation::load))?;
    let norm = children.ask(loader.field("norm", Norm::load))?;
    let projection = children.ask(loader.field(projection, Projection::load))?;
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
            l.field("final_layer", |l| {
                // Both heads read these checkpoint subtrees at the same physical prefix.
                l.share(&["adaln_proj.linear", "norm"], |l| {
                    let mut children = Children::default();
                    let video = children.ask(head(l, "video_out"))?;
                    let audio = children.ask(l.tied("", "", |l| head(l, "audio_out")))?;
                    children
                        .node(video.zip(audio))
                        .map(|(video, audio)| Self(PairedHead { video, audio }))
                })
            })
        })
    }
}

// BlockWeights

/// The BF16 values of the tensor `S` stored as `name`.
fn stored<S: M + 'static>(loader: &mut Loader<'_>, name: &str) -> Result<Reader<Vec<bf16>>, Error> {
    let values = loader.field(name, |l| l.host::<bf16, S, S>())?;
    Ok(values.map(HostTensor::into_vec))
}

/// A leaf that `pack` lays the stored `S` out as.
fn packed<S: M + 'static, E: M + 'static>(
    loader: &mut Loader<'_>,
    name: &str,
    pack: fn(&[bf16]) -> HostTensor<bf16, m![{ Chip }, { E }]>,
) -> Result<Source<bf16, Chip, E>, Error> {
    loader.leaf(|l| Ok(stored::<S>(l, name)?.map(move |values| pack(&values))))
}

/// A leaf that `pack` lays the stored `A` and `B` out as, refused together when either is absent.
fn joined<A: M + 'static, B: M + 'static, E: M + 'static>(
    loader: &mut Loader<'_>,
    [first, second]: [&str; 2],
    pack: fn(&[bf16], &[bf16]) -> HostTensor<bf16, m![{ Chip }, { E }]>,
) -> Result<Source<bf16, Chip, E>, Error> {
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

/// The halves of the stored `S`, each a leaf that `pack` lays out.
fn halves<S: M + 'static, E: M + 'static>(
    loader: &mut Loader<'_>,
    name: &str,
    pack: fn(&[bf16], usize) -> HostTensor<bf16, m![{ Chip }, { E }]>,
) -> Result<[Source<bf16, Chip, E>; 2], Error> {
    loader.several(|l| {
        let values = stored::<S>(l, name)?;
        let half = |half| values.clone().map(move |values| pack(&values, half));
        Ok([half(0), half(1)])
    })
}

/// Every leaf is packed from the checkpoint on its own, when a later stage takes it.
impl Load for BlockWeights<host::Storage> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let adaln = children.ask(joined::<m![FullMod, TimeFeatures], m![FullMod], _>(
                l,
                ["adaln_proj.linear.weight", "adaln_proj.linear.bias"],
                pack_adaln,
            ))?;
            let norm1 = children.ask(packed::<m![Width], _>(l, "norm1.weight", |gain| {
                HostTensor::from_vec(gain.repeat(Chip::SIZE))
            }))?;
            let qkv_proj = children.ask(packed::<
                m![{ Symbol<Rows<{ 3 * Attended::SIZE }>> }, Width],
                _,
            >(l, "attn.qkv_proj.weight", pack_qkv))?;
            let head_norms = children.ask(l.pair(|l| {
                let mut children = Children::default();
                let query = children.ask(stored::<m![HeadWidth]>(l, "attn.q_norm.weight"))?;
                let key = children.ask(stored::<m![HeadWidth]>(l, "attn.k_norm.weight"))?;
                let (query, key) = children.node(query.zip(key))?;
                let (gains, bounded) = ((query.clone(), key.clone()), (query, key));
                Ok((
                    Reader::new(move || Ok(pack_head_norms(&gains.0.read()?, &gains.1.read()?))),
                    Reader::new(move || {
                        let bounded = bounds_scores(&bounded.0.read()?, &bounded.1.read()?);
                        let bounded = vec![i32::from(bounded); Chip::SIZE];
                        Ok(HostTensor::<i32, m![{ Chip }, 1]>::from_vec(bounded))
                    }),
                ))
            }))?;
            let out_proj = children.ask(packed::<m![Width, Attended], _>(
                l,
                "attn.out_proj.weight",
                pack_out,
            ))?;
            let norm2 = children.ask(packed::<m![Width], _>(l, "norm2.weight", |gain| {
                HostTensor::from_vec(gain.repeat(Chip::SIZE))
            }))?;
            let up = "mlp.fc1.weight";
            let gate_proj = children.ask(halves::<
                m![{ Symbol<Rows<{ 2 * Expanded::SIZE }>> }, Width],
                _,
            >(l, up, pack_wide::<false>))?;
            let up_proj = children.ask(halves::<
                m![{ Symbol<Rows<{ 2 * Expanded::SIZE }>> }, Width],
                _,
            >(l, up, pack_wide::<true>))?;
            let down_proj = children.ask(halves::<m![Width, Expanded], _>(
                l,
                "mlp.fc2.weight",
                pack_down,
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

// # Host images of a joint block's tensors, in the block's device layouts

const CHIPS: usize = ChipAxis::SIZE;
const WIDTH: usize = Width::SIZE;
const HEAD: usize = HeadWidth::SIZE;
const TIME: usize = TimeFeatures::SIZE;
const HEADS: usize = <Heads<Attended>>::SIZE;
const INTER: usize = Expanded::SIZE;

/// Rotated pairs of a head; its other channels keep their order.
const ANGLES: usize = 48;
const ZERO: bf16 = bf16::from_bits(0);

/// Checkpoint channel at `lane` of a head whose rotated pairs sit across its two halves.
const fn head_channel(lane: usize) -> usize {
    let (half, lane) = (lane / 64, lane % 64);
    if lane < ANGLES {
        half * ANGLES + lane
    } else {
        2 * ANGLES + half * 16 + lane - ANGLES
    }
}

/// Visits every index of a row-major `shape` in order.
fn image<const N: usize>(
    shape: [usize; N],
    value: impl Fn([usize; N]) -> bf16 + Sync,
) -> Vec<bf16> {
    let total: usize = shape.iter().product();
    let mut out = vec![ZERO; total];
    let chunk = total.div_ceil(32);
    std::thread::scope(|s| {
        for (part, out) in out.chunks_mut(chunk).enumerate() {
            let value = &value;
            s.spawn(move || {
                for (offset, out) in out.iter_mut().enumerate() {
                    let mut flat = part * chunk + offset;
                    let mut index = [0; N];
                    for axis in (0..N).rev() {
                        index[axis] = flat % shape[axis];
                        flat /= shape[axis];
                    }
                    *out = value(index);
                }
            });
        }
    });
    out
}

/// The modulation's `weight` and `bias`, whose bias is a column of its own past the time features.
fn pack_adaln(weight: &[bf16], bias: &[bf16]) -> HostTensor<bf16, m![{ Chip }, { AdalnLayout }]> {
    HostTensor::from_vec(image(
        [CHIPS, 9, 2, 8, 32, 168, Time::SIZE / 32],
        |[chip, tile, cl, sl, k, row, e]| {
            let output = chip * 24192 + tile * 2688 + cl * 1344 + sl * 168 + row;
            match k * (Time::SIZE / 32) + e {
                feature @ 0..TIME => weight[output * TIME + feature],
                TIME => bias[output],
                _ => ZERO,
            }
        },
    ))
}

/// The joined projection. Padded head `8 * c + s` is local head `2 * s + c`. A slice's 168 lanes
/// are a whole head and 40 lanes of the value heads that split; parts 7, 15, 23 and 31 hold a
/// whole value head.
fn pack_qkv(weight: &[bf16]) -> HostTensor<bf16, m![{ Chip }, { QkvLayout }]> {
    HostTensor::from_vec(image([CHIPS, 8, 32, 672, 168], |[chip, sl, k, lane, e]| {
        let (part, lane) = (sl * 4 + lane / 168, lane % 168);
        let (half, slot) = (part / 16, part % 16);
        let (kind, head, channel) = match lane {
            HEAD.. => {
                let split = slot * 40 + lane - HEAD;
                (2, 8 * half + split / HEAD, split % HEAD)
            }
            _ if slot % 8 == 7 => (2, 8 * half + 5 + slot / 8, lane),
            _ => (half, slot, head_channel(lane)),
        };
        let head = chip * 14 + 2 * (head % 8) + head / 8;
        weight[((head * 3 + kind) * HEAD + channel) * WIDTH + k * 168 + e]
    }))
}

/// The gains of the queries' and of the keys' norm.
fn pack_head_norms(
    query: &[bf16],
    key: &[bf16],
) -> HostTensor<bf16, m![{ Chip }, { HeadNormLayout }]> {
    let gains: Vec<bf16> = [query, key]
        .into_iter()
        .flat_map(|norm| (0..HEAD).map(|lane| norm[head_channel(lane)]))
        .collect();
    HostTensor::from_vec(gains.repeat(CHIPS))
}

fn pack_out(weight: &[bf16]) -> HostTensor<bf16, m![{ Chip }, { OutLayout }]> {
    HostTensor::from_vec(
        image([8, 32, 672, 224], |[sl, k, row, e]| {
            weight[(sl * 672 + row) * HEADS * HEAD + k * 224 + e]
        })
        .repeat(CHIPS),
    )
}

/// Half `half` of the gate features of the joined `weight`, or where `UP` of the up features after them.
fn pack_wide<const UP: bool>(
    weight: &[bf16],
    half: usize,
) -> HostTensor<bf16, m![{ Chip }, { UpLayout }]> {
    let first = usize::from(UP) * INTER + half * INTER / 2;
    HostTensor::from_vec(
        image([2, 8, 32, 448, 168], |[pair, sl, k, row, e]| {
            let output = first + pair * 3584 + sl * 448 + row;
            weight[output * WIDTH + k * 168 + e]
        })
        .repeat(CHIPS),
    )
}

/// The inputs of the down projection's `weight` in half `half`.
fn pack_down(weight: &[bf16], half: usize) -> HostTensor<bf16, m![{ Chip }, { DownLayout }]> {
    HostTensor::from_vec(
        image([8, 32, 672, 224], |[sl, k, row, e]| {
            weight[(sl * 672 + row) * INTER + half * INTER / 2 + k * 224 + e]
        })
        .repeat(CHIPS),
    )
}

// # Projections whose FP32 coefficients are held as two BF16 parts

fn read_stored<In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<(Reader<Vec<f32>>, Reader<Vec<f32>>), Error> {
    let mut children = Children::default();
    let weight = children.ask(loader.field("weight", |l| l.floats(&[Out::SIZE, In::SIZE])))?;
    let bias = children.ask(loader.field("bias", |l| l.floats(&[Out::SIZE])))?;
    children.node(weight.zip(bias))
}

// Precise

impl<In, Out, Chips, WI, WO, C, W, O> Load
    for Precise<In, Out, Chips, Linear<Weight<WI, WO, C, Source<bf16, C, W>>>, Source<f32, C, O>>
where
    In: AxisName,
    Out: AxisName,
    Chips: M + 'static,
    WI: AxisName,
    WO: AxisName,
    C: M + 'static,
    W: M + 'static,
    O: M + 'static,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (weight, bias) = loader.pair(|l| {
            let (weight, bias) = read_stored::<In, Out>(l)?;
            let stacked = weight.map(|weight| {
                let (high, low) = weight
                    .into_iter()
                    .map(split)
                    .unzip::<_, _, Vec<_>, Vec<_>>();
                [high, low].concat()
            });
            Ok((
                stacked.host::<m![{ Symbol<Stacked<Out>> }, In]>(),
                bias.host::<m![Out]>(),
            ))
        })?;
        Ok(Self {
            weight: Linear::new(Weight::new(weight), ()),
            bias,
            shape: PhantomData,
        })
    }
}

// Embedding

impl<In, Out, Chips, WI, WO, C, W, O> Load
    for Embedding<In, Out, Chips, Linear<Weight<WI, WO, C, Source<bf16, C, W>>>, Source<f32, C, O>>
where
    In: AxisName,
    Out: AxisName,
    Chips: M + 'static,
    WI: AxisName,
    WO: AxisName,
    C: M + 'static,
    W: M + 'static,
    O: M + 'static,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (weight, bias) = loader.pair(|l| {
            let (weight, bias) = read_stored::<In, Out>(l)?;
            let coefficients = weight.map(|weight| {
                let (high, low) = weight
                    .into_iter()
                    .map(split)
                    .unzip::<_, _, Vec<_>, Vec<_>>();
                let (inputs, outputs) = (In::SIZE, Out::SIZE);
                let mut coefficients = vec![bf16::from_f32(0.0); 2 * outputs * 2 * inputs];
                for (o, row) in high.chunks_exact(inputs).enumerate() {
                    let dst = &mut coefficients[o * 2 * inputs..][..2 * inputs];
                    dst[..inputs].copy_from_slice(row);
                    dst[inputs..].copy_from_slice(row);
                }
                for (o, row) in low.chunks_exact(inputs).enumerate() {
                    coefficients[(outputs + o) * 2 * inputs..][..inputs].copy_from_slice(row);
                }
                coefficients
            });
            Ok((
                coefficients.host::<m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>(),
                bias.host::<m![Out]>(),
            ))
        })?;
        Ok(Self {
            weight: Linear::new(Weight::new(weight), ()),
            bias,
            shape: PhantomData,
        })
    }
}

// TimeEmbedding

impl<Hidden, Out, Chips, First, Second, C, F> Load
    for TimeEmbedding<Hidden, Out, Chips, First, Second, Source<f32, C, F>>
where
    Hidden: AxisName,
    Out: AxisName,
    Chips: M + 'static,
    First: Load,
    Second: Load,
    C: M + 'static,
    F: M + 'static,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let first = children.ask(l.field("proj_in", First::load))?;
            let second = children.ask(l.field("proj_out", Second::load))?;
            let (first, second) = children.node(first.zip(second))?;
            let frequencies = l.field("frequencies", |l| {
                l.constant(|_| {
                    let values: Vec<f32> = (0..Frequency::SIZE)
                        .map(|j| (-(10000f32.ln()) * j as f32 / Frequency::SIZE as f32).exp())
                        .collect();
                    Ok(Reader::ready(values).host::<m![Frequency]>())
                })
            })?;
            Ok(Self {
                frequencies,
                first,
                second,
                shape: PhantomData,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::block::BlockWeights;

    use crate::checkpoint::{Checkpoint, Loader};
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
            Loader::new(&Checkpoint::from_tensors(tensors.clone()))
                .load_at::<BlockWeights<host::Storage>>("blocks.0")
                .map(drop)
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
