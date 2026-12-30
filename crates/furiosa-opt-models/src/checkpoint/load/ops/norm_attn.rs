//! [`Load`] implementations for normalization, embedding, and attention functional.

use std::borrow::Cow;
use std::marker::PhantomData;

use furiosa_opt_kernels::functional::attention::full::{HeadNorm, Joint, Projection, head};
use furiosa_opt_kernels::functional::embedding::Embedding;
use furiosa_opt_kernels::functional::linear::Linear;
use furiosa_opt_kernels::functional::normalization::{LayerNorm, RmsNorm, UnitRmsNorm};
use furiosa_opt_kernels::functional::rotary::Rotary;
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;

use crate::Error;
use crate::checkpoint::load::{HostReader, Layers, Target};
use crate::checkpoint::{Checkpoint, Children, Load, Loader, Reader};
use crate::tensor::{Dtype, TensorView};

// UnitRmsNorm

impl<Width: AxisName, const EPSILON: usize, Chips: M + 'static, T> Load
    for UnitRmsNorm<Width, EPSILON, Chips, T>
where
    T: Target<HostReader<bf16, m![{ Chips }, { m![Width] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("weight", "weight", |l| {
                l.constant(|_| {
                    let ones = vec![bf16::from_f32(1.0); Chips::SIZE * Width::SIZE];
                    Ok(Reader::ready(ones).host::<m![{ Chips }, { m![Width] }]>())
                })
            })
            .map(|ones| Self(RmsNorm::new(ones)))
        })
    }
}

// LayerNorm

impl<W: Load, Epsilon, const EPSILON: usize> Load for LayerNorm<W, Epsilon, EPSILON>
where
    Epsilon: Target<HostReader<f32, m![{ m![1] }, { m![1] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", W::load))?;
            let bias = children.ask(l.field("bias", "bias", W::load))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            let epsilon = l.field("epsilon", "epsilon", |l| {
                l.constant(|_| {
                    Ok(Reader::ready(vec![f32::from_bits(EPSILON as u32)])
                        .host::<m![{ m![1] }, { m![1] }]>())
                })
            })?;
            Ok(Self::new(weight, bias, epsilon))
        })
    }
}

// Embedding

fn embedding_table<Vocabulary: AxisName, Hidden: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![Vocabulary, Hidden]>, Error> {
    // Check the tensor header before reading config so absent delta leaves stay cleanly optional.
    let (name, (dtype, shape)) = loader.header()?;
    let rows = loader.vocab_rows(shape, Vocabulary::SIZE)?;
    TensorView::admit_bf16(dtype, &name)?;
    if shape != [rows, Hidden::SIZE] {
        return Err(Error::InvalidData {
            name,
            reason: format!(
                "shape {shape:?}, the leaf holds {rows} rows of {}",
                Hidden::SIZE
            ),
        });
    }
    let stored = loader.stored(&name);
    Ok(Reader::new(move || {
        let view = stored.view();
        let total = Vocabulary::SIZE * Hidden::SIZE * size_of::<bf16>();
        let table = match view.bf16(&name)? {
            Cow::Owned(mut table) => {
                table.resize(total, 0);
                table
            }
            Cow::Borrowed(src) if src.len() == total => src.to_vec(),
            Cow::Borrowed(src) => {
                let mut table = vec![0_u8; total];
                table[..src.len()].copy_from_slice(src);
                table
            }
        };
        HostTensor::try_from(HostBuffer::from_vec(table)).map_err(|error| Error::InvalidData {
            name: name.clone(),
            reason: error.to_string(),
        })
    }))
}

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, P> Load
    for Embedding<Vocabulary, Hidden, Chips, P>
where
    P: Target<HostReader<bf16, m![Vocabulary, Hidden]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("weight", "weight", |l| {
                l.leaf(embedding_table::<Vocabulary, Hidden>)
            })
            .map(Self::new)
        })
    }
}

// full::HeadNorm and replicated BF16 gain target

fn replicate_gain<Head: AxisName, Chips: M>(
    gain: HostTensor<f32, m![{ Chips }, { m![Head] }]>,
) -> HostTensor<bf16, m![{ Chips }, { head::Replicated<Head> }]> {
    let replicated = gain
        .into_vec()
        .chunks(Head::SIZE)
        .flat_map(|head| {
            head.iter()
                .map(|&value| bf16::from_f32(value))
                .cycle()
                .take(<head::Replicated<Head> as M>::SIZE)
        })
        .collect::<Vec<_>>();
    HostTensor::from_vec(replicated)
}

impl<Head: AxisName, Chips: M + 'static, T> Target<HostReader<f32, m![{ Chips }, { m![Head] }]>>
    for Parameter<head::Replicated<Head>, Chips, T>
where
    T: Target<HostReader<bf16, m![{ Chips }, { head::Replicated<Head> }]>>,
{
    fn depth() -> Option<usize> {
        T::depth()
    }

    fn fill(layers: Layers<HostReader<f32, m![{ Chips }, { m![Head] }]>>) -> Self {
        let gains = layers.map(|gain| gain.map(replicate_gain::<Head, Chips>));
        Self::new(T::fill(gains))
    }
}

fn head_gain<Head: AxisName, Rotated: AxisName, Chips: M>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ Chips }, { m![Head] }]>, Error> {
    let (name, (dtype, shape)) = loader.header()?;
    let invalid = |reason| Error::InvalidData {
        name: name.clone(),
        reason,
    };
    if shape != [Head::SIZE] {
        return Err(invalid(format!(
            "shape {shape:?}, the leaf holds {:?}",
            [Head::SIZE]
        )));
    }
    if !matches!(dtype, Dtype::F32 | Dtype::Bf16 | Dtype::F16) {
        return Err(invalid(format!(
            "stored as {dtype}, the leaf holds FP32 values"
        )));
    }
    let stored = loader.stored(&name);
    Ok(Reader::new(move || {
        let view = stored.view();
        let values = Checkpoint::floats(&view).expect("float dtype admitted above");
        let mut ordered = vec![0.0_f32; Head::SIZE];
        for (dim, value) in values.into_iter().enumerate() {
            ordered[Rotary::<Head, Rotated>::paired(dim)] = value;
        }
        Ok(HostTensor::from_vec(ordered.repeat(Chips::SIZE)))
    }))
}

impl<Head: AxisName, Chips: M + 'static, P, Epsilon, const EPSILON: usize, Rotated: AxisName> Load
    for HeadNorm<Head, Chips, P, Epsilon, EPSILON, Rotated>
where
    P: Target<HostReader<f32, m![{ Chips }, { m![Head] }]>>,
    Epsilon: Target<HostReader<f32, m![{ Chips }, { m![1] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let weight = l.field("weight", "weight", |l| {
                l.leaf(head_gain::<Head, Rotated, Chips>)
            })?;
            let epsilon = l.field("epsilon", "epsilon", |l| {
                l.constant(|_| {
                    let values = vec![f32::from_bits(EPSILON as u32); Chips::SIZE];
                    Ok(Reader::ready(values).host::<m![{ Chips }, { m![1] }]>())
                })
            })?;
            Ok(Self {
                weight,
                epsilon,
                head: PhantomData,
            })
        })
    }
}

// full::Projection

/// How a checkpoint stores the query, key and value heads of a projection's chips.
#[derive(Clone, Copy)]
enum Heads {
    /// One chip's complete set, which every chip takes.
    Replicated,
    /// Every chip's, in consecutive shares.
    Sharded,
}

fn joint_qkv<In: AxisName, W: AxisName, Chips: M, Head: AxisName, Rotated: AxisName>(
    loader: &mut Loader<'_>,
    heads: Heads,
) -> Result<HostReader<bf16, m![{ Chips }, { m![{ Symbol<Joint<W>> }, In] }]>, Error> {
    const { assert!(W::SIZE > 0 && In::SIZE > 0 && W::SIZE.is_multiple_of(Head::SIZE)) };
    let (name, (dtype, shape)) = loader.header()?;
    let invalid = |reason: String| Error::InvalidData {
        name: name.clone(),
        reason,
    };
    let rows = Joint::<W>::SIZE;
    let (layout, expected) = match heads {
        Heads::Replicated => ("replicated", [rows, In::SIZE]),
        Heads::Sharded => ("sharded", [Chips::SIZE * rows, In::SIZE]),
    };
    if shape != expected {
        return Err(invalid(format!(
            "shape {shape:?}, expected {layout} QKV shape {expected:?}"
        )));
    }
    TensorView::admit_bf16(dtype, &name)?;
    let stored = loader.stored(&name);
    Ok(Reader::new(move || {
        let view = stored.view();
        let data = view.bf16(&name)?;
        let src: &[u8] = &data;
        let (count, row) = (W::SIZE / Head::SIZE, In::SIZE * size_of::<bf16>());
        let fill = move |first: usize, image: &mut [u8]| {
            for head in 0..count {
                for part in 0..3 {
                    for dim in 0..Head::SIZE {
                        let to = match part {
                            2 => dim,
                            _ => Rotary::<Head, Rotated>::paired(dim),
                        };
                        let from = (((first + head) * 3 + part) * Head::SIZE + dim) * row;
                        let at = ((part * count + head) * Head::SIZE + to) * row;
                        image[at..][..row].copy_from_slice(&src[from..][..row]);
                    }
                }
            }
        };
        let chip_bytes = rows * row;
        let mut joint = vec![0_u8; Chips::SIZE * chip_bytes];
        match heads {
            Heads::Replicated => {
                let (first, rest) = joint.split_at_mut(chip_bytes);
                fill(0, first);
                for image in rest.chunks_exact_mut(chip_bytes) {
                    image.copy_from_slice(first);
                }
            }
            Heads::Sharded => joint
                .par_chunks_exact_mut(chip_bytes)
                .enumerate()
                .for_each(|(chip, image)| fill(chip * count, image)),
        }
        HostTensor::try_from(HostBuffer::from_vec(joint)).map_err(|error| Error::InvalidData {
            name: name.clone(),
            reason: error.to_string(),
        })
    }))
}

/// Projects every row on each chip, so each takes all heads.
impl<In: AxisName, W: AxisName, Chips: M + 'static, T, Head: AxisName, Rotated: AxisName> Load
    for Projection<Linear<In, Joint<W>, Chips, T>, Head, Rotated>
where
    Linear<In, Joint<W>, Chips, T>:
        Target<HostReader<bf16, m![{ Chips }, { m![{ Symbol<Joint<W>> }, In] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("0", "qkv_proj.weight", |l| {
                l.leaf(|l| joint_qkv::<In, W, Chips, Head, Rotated>(l, Heads::Replicated))
            })
            .map(Self::new)
        })
    }
}
