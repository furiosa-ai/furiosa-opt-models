//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! normalization, embedding, rotary, and attention ops.

use std::borrow::Cow;
use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::ops::attention::full::{
    HeadNorm, Joined as FullJoined, Joint, Projection, UnitDivision, head,
};
use furiosa_opt_kernels::ops::attention::gqa::causal::Causal;
use furiosa_opt_kernels::ops::attention::{Attention, Flash, Packed, Split, Strategy};
use furiosa_opt_kernels::ops::embedding::{Embedding, Factorized};
use furiosa_opt_kernels::ops::linear::Linear;
use furiosa_opt_kernels::ops::normalization::{
    AdaptiveRms, FinalNorm, LayerNorm, PerRow, RmsNorm, UnitRmsNorm,
};
use furiosa_opt_kernels::ops::rotary::{Coefficients, Component, Rotary, SplitHalf};
use furiosa_opt_kernels::tensor::Weight;
use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;

use super::super::{HostReader, Target, load_host, load_host_const, ready_vec};
use crate::Error;
use crate::checkpoint::{Checkpoint, Children, Load, Loader};
use crate::tensor::{Dtype, dtype};

parameters! {
    [Parameter; Width: AxisName, const EPSILON: usize, Chips: M]
    RmsNorm<Width, EPSILON, Chips, Parameter>;
    In<Space> = RmsNorm<Width, EPSILON, Chips, Parameter::In<Space>>;
    RmsNorm::new { weight: Parameter }
}

// UnitRmsNorm

impl<Width: AxisName, const EPSILON: usize, Chips: M + 'static, T> Load
    for UnitRmsNorm<Width, EPSILON, Chips, T>
where
    T: Target<HostReader<bf16, m![{ Chips }, { m![Width] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("weight", "weight", |l| {
                load_host_const(l, |_| {
                    Ok(ready_vec::<bf16, m![{ Chips }, { m![Width] }]>(vec![
                        bf16::from_f32(1.0);
                        Chips::SIZE * Width::SIZE
                    ]))
                })
            })
            .map(|ones| Self(RmsNorm::new(ones)))
        })
    }
}

leaves! {
    [T; Width: AxisName, const EPSILON: usize, Chips: M] UnitRmsNorm<Width, EPSILON, Chips, T>;
    In<Space> = UnitRmsNorm<Width, EPSILON, Chips, T::In<Space>>;
    { 0: RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>> }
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
                load_host_const(l, |_| {
                    Ok(ready_vec::<f32, m![{ m![1] }, { m![1] }]>(vec![
                        f32::from_bits(EPSILON as u32),
                    ]))
                })
            })?;
            Ok(Self::new(weight, bias, epsilon))
        })
    }
}

leaves! {
    [W, Epsilon; const EPSILON: usize] LayerNorm<W, Epsilon, EPSILON>;
    In<Space> = LayerNorm<W::In<Space>, Epsilon::In<Space>, EPSILON>;
    LayerNorm::new {
        weight: W,
        bias: W,
        epsilon: Epsilon,
    }
}

parameters! {
    [T; Width: AxisName, const EPSILON: usize, Chips: M] AdaptiveRms<Width, EPSILON, Chips, T>;
    In<Space> = AdaptiveRms<Width, EPSILON, Chips, T::In<Space>>;
    { weight: Weight<m![Width], Chips, T> }
}

parameters! {
    [T; Width: AxisName, const EPSILON: usize, Chips: M] FinalNorm<Width, EPSILON, Chips, T>;
    In<Space> = FinalNorm<Width, EPSILON, Chips, T::In<Space>>;
    { weight: Weight<m![Width], Chips, T> }
}

parameters! {
    PerRow<Norm> { 0: Norm = "" }
}

// Embedding

fn embedding_table<Vocabulary: AxisName, Hidden: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![Vocabulary, Hidden]>, Error> {
    loader.compare()?;
    // Check the tensor header before reading config so absent delta leaves stay cleanly optional.
    let (name, (dtype, shape)) = loader.header()?;
    let rows = loader.vocab_rows(shape, Vocabulary::SIZE)?;
    Checkpoint::admit_bf16(dtype, &name)?;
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
    Ok(Arc::new(move || {
        let view = stored.view(&name)?;
        let total = Vocabulary::SIZE * Hidden::SIZE * size_of::<bf16>();
        let table = match Checkpoint::bf16(&view, &name)? {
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

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, Parameter> Load
    for Embedding<Vocabulary, Hidden, Chips, Parameter>
where
    Parameter: Target<HostReader<bf16, m![Vocabulary, Hidden]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("weight", "weight", |l| {
                load_host(l, embedding_table::<Vocabulary, Hidden>)
            })
            .map(Self::new)
        })
    }
}

leaves! {
    [Parameter; Vocabulary: AxisName, Hidden: AxisName, Chips: M]
    Embedding<Vocabulary, Hidden, Chips, Parameter>;
    In<Space> = Embedding<Vocabulary, Hidden, Chips, Parameter::In<Space>>;
    Embedding::new { weight: Parameter }
}

parameters! {
    Factorized<Table> { table: Table = "" }
}

parameters! {
    [Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M]
    Rotary<Head, Rotated, D, Chips> => Self::new(),
}

// SplitHalf (Transfer only; decoder.rs owns config-derived TableIn Load)

leaves! {
    [Frequency; Head: AxisName] SplitHalf<Head, Frequency>;
    In<Space> = SplitHalf<Head, Frequency::In<Space>>;
    { frequency: Frequency; head: PhantomData }
}

parameters! {
    Component<T> { phase: T, sign: T }
}

parameters! {
    [T; Rotated: AxisName, Chips: M] Coefficients<Rotated, Chips, T>;
    In<Space> = Coefficients<Rotated, Chips, T::In<Space>>;
    {
        low: Component<T>,
        high: Component<T>,
        amplitude: T;
        shape: PhantomData,
    }
}

parameters! {
    [Heads, Scale; const STRATEGY: Strategy, const FLASH: Flash]
    Attention<Heads, Scale, STRATEGY, FLASH>;
    In<Space> = Attention<Heads::In<Space>, Scale::In<Space>, STRATEGY, FLASH>;
    { heads: Heads, scale: Scale }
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
    for Weight<head::Replicated<Head>, Chips, T>
where
    T: Target<HostReader<bf16, m![{ Chips }, { head::Replicated<Head> }]>>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<HostReader<f32, m![{ Chips }, { m![Head] }]>, Error>,
    ) -> Result<Self, Error> {
        load_host::<bf16, m![{ Chips }, { head::Replicated<Head> }], T>(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || {
                Ok(replicate_gain::<Head, Chips>(reader()?))
            }))
        })
        .map(Self::new)
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(
            &mut Loader<'_>,
        ) -> Result<HostReader<f32, m![{ Chips }, { m![Head] }]>, Error>,
    ) -> Result<Self, Error> {
        load_host_const::<bf16, m![{ Chips }, { head::Replicated<Head> }], T>(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || {
                Ok(replicate_gain::<Head, Chips>(reader()?))
            }))
        })
        .map(Self::new)
    }
}

fn head_gain<Head: AxisName, Rotated: AxisName, Chips: M>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ Chips }, { m![Head] }]>, Error> {
    loader.compare()?;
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
    Ok(Arc::new(move || {
        let view = stored.view(&name)?;
        let values = Checkpoint::floats(&view).expect("float dtype admitted above");
        let mut ordered = vec![0.0_f32; Head::SIZE];
        for (dim, value) in values.into_iter().enumerate() {
            ordered[Rotary::<Head, Rotated>::paired(dim)] = value;
        }
        Ok(HostTensor::from_vec(ordered.repeat(Chips::SIZE)))
    }))
}

impl<
    Head: AxisName,
    Chips: M + 'static,
    Parameter,
    Epsilon,
    const EPSILON: usize,
    Rotated: AxisName,
> Load for HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
where
    Parameter: Target<HostReader<f32, m![{ Chips }, { m![Head] }]>>,
    Epsilon: Target<HostReader<f32, m![{ Chips }, { m![1] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let weight = l.field("weight", "weight", |l| {
                load_host(l, head_gain::<Head, Rotated, Chips>)
            })?;
            let epsilon = l.field("epsilon", "epsilon", |l| {
                load_host_const(l, |_| {
                    Ok(ready_vec::<f32, m![{ Chips }, { m![1] }]>(vec![
                        f32::from_bits(EPSILON as u32);
                        Chips::SIZE
                    ]))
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

leaves! {
    [Parameter, Epsilon; Head: AxisName, Chips: M, const EPSILON: usize, Rotated]
    HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>;
    In<Space> = HeadNorm<Head, Chips, Parameter::In<Space>, Epsilon::In<Space>, EPSILON, Rotated>;
    { weight: Parameter, epsilon: Epsilon; head: PhantomData }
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
    loader.compare()?;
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
    Checkpoint::admit_bf16(dtype, &name)?;
    let stored = loader.stored(&name);
    Ok(Arc::new(move || {
        let view = stored.view(&name)?;
        let data = Checkpoint::bf16(&view, &name)?;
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
                load_host(l, |l| {
                    joint_qkv::<In, W, Chips, Head, Rotated>(l, Heads::Replicated)
                })
            })
            .map(Self::new)
        })
    }
}

/// Projects the rows gathered from every chip, so each takes its own share of the heads.
impl<In: AxisName, W: AxisName, Chips: M + 'static, T, Head: AxisName, Rotated: AxisName> Load
    for FullJoined<Projection<Linear<In, Joint<W>, Chips, T>, Head, Rotated>>
where
    Linear<In, Joint<W>, Chips, T>:
        Target<HostReader<bf16, m![{ Chips }, { m![{ Symbol<Joint<W>> }, In] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("0", "", |l| {
                l.field("0", "qkv_proj.weight", |l| {
                    load_host(l, |l| {
                        joint_qkv::<In, W, Chips, Head, Rotated>(l, Heads::Sharded)
                    })
                })
            })
            .map(|linear| Self(Projection::new(linear)))
        })
    }
}

leaves! {
    [L; Head, Rotated] Projection<L, Head, Rotated>;
    In<Space> = Projection<L::In<Space>, Head, Rotated>;
    Projection::new { 0: L }
}

leaves! {
    FullJoined<P> { 0: P }
}

parameters! {
    [Head: AxisName, const EPSILON: usize] UnitDivision<Head, EPSILON> => Self(PhantomData),
}

parameters! {
    [
        Placement: M, Query: AxisName, LocalKv: AxisName, Groups: AxisName, Head: AxisName,
        const SCALE: usize,
    ]
    Causal<Placement, Query, LocalKv, Groups, Head, SCALE> => Self::default(),
    [Width, KvHeads, Groups, Head] Split<Width, KvHeads, Groups, Head> => Self::new(),
}

fn join_packed<KvHeads: AxisName, S: M + 'static, D: MaterializableScalar>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<D, m![{ m![1] }, { S }]>, Error> {
    let name = loader.name();
    let parent = name.strip_suffix("weight").unwrap_or(&name);
    let names = ["q_proj", "k_proj", "v_proj"].map(|part| format!("{parent}{part}.weight"));
    names.iter().for_each(|part| loader.read(part));
    let missing: Vec<String> = names
        .iter()
        .filter(|part| loader.source().header(part).is_none())
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(Error::Missing(missing));
    }
    let parts = names.map(|part| {
        let (stored_dtype, shape) = loader.source().header(&part).expect("checked above");
        (part, stored_dtype, shape)
    });
    let held = dtype::<D>().map_err(|error| Error::Unsupported {
        name: parts[0].0.clone(),
        reason: error.to_string(),
    })?;
    let width = parts[0].2.last().copied().unwrap_or(0);
    for (part, _, shape) in &parts {
        let invalid = |reason: String| Error::InvalidData {
            name: part.clone(),
            reason,
        };
        match shape {
            [rows, columns] if rows % KvHeads::SIZE == 0 && *columns == width => {}
            shape => {
                return Err(invalid(format!(
                    "shape {shape:?}, the leaf holds {} heads of rows of {width}",
                    KvHeads::SIZE
                )));
            }
        }
    }
    let rows: usize = parts.iter().map(|(_, _, shape)| shape[0]).sum();
    if rows * width != <S as M>::SIZE {
        return Err(Error::InvalidData {
            name: parts[0].0.clone(),
            reason: format!(
                "{rows} rows of {width} joined, the leaf holds {} elements",
                <S as M>::SIZE
            ),
        });
    }
    for (part, stored_dtype, _) in &parts {
        match held {
            Dtype::Bf16 => Checkpoint::admit_bf16(*stored_dtype, part)?,
            _ if *stored_dtype == held => {}
            _ => {
                return Err(Error::InvalidData {
                    name: part.clone(),
                    reason: format!("stored as {stored_dtype}, the leaf holds {held}"),
                });
            }
        }
    }
    let stored = parts.map(|(part, ..)| {
        let entry = loader.stored(&part);
        (part, entry)
    });
    Ok(Arc::new(move || {
        let views = stored
            .iter()
            .map(|(part, entry)| entry.view(part))
            .collect::<Result<Vec<_>, _>>()?;
        let data = views
            .iter()
            .zip(&stored)
            .map(|(view, (part, _))| match held {
                Dtype::Bf16 => Checkpoint::bf16(view, part),
                _ => Ok(Cow::Borrowed(view.data())),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let joined = (0..KvHeads::SIZE)
            .flat_map(|block| {
                data.iter().flat_map(move |bytes| {
                    let stride = bytes.len() / KvHeads::SIZE;
                    &bytes[block * stride..][..stride]
                })
            })
            .copied()
            .collect();
        HostTensor::try_from(HostBuffer::from_vec(joined)).map_err(|error| Error::InvalidData {
            name: stored[0].0.clone(),
            reason: error.to_string(),
        })
    }))
}

impl<KvHeads: AxisName, S: M + 'static, Space: Memory, D: MaterializableScalar> Load
    for Packed<KvHeads, S, Space, D>
where
    Space::Tensor<D, m![1], S>: Target<HostReader<D, m![{ m![1] }, { S }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            load_host(l, join_packed::<KvHeads, S, D>).map(|tensor| Self(tensor, PhantomData))
        })
    }
}

leaves! {
    [; KvHeads: AxisName, S: M + 'static, D: MaterializableScalar] Packed<KvHeads, S, Hbm, D>;
    In<Space> = Packed<KvHeads, S, Space, D>;
    { 0 as "": HbmTensor<D, m![1], S>; 1: PhantomData }
}
