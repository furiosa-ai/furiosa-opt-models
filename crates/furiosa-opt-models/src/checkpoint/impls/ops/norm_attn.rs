//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for normalization,
//! embedding, rotary, and attention ops.

use std::borrow::Cow;
use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::ops::attention::full::{
    HeadNorm, Joined as FullJoined, Joint, Projection, QkvSource, UnitDivision, head,
};
use furiosa_opt_kernels::ops::attention::gqa::causal::Causal;
use furiosa_opt_kernels::ops::attention::{Attention, Packed, Split};
use furiosa_opt_kernels::ops::embedding::{Embedding, Factorized};
use furiosa_opt_kernels::ops::linear::Linear;
use furiosa_opt_kernels::ops::normalization::{
    AdaptiveRms, FinalNorm, LayerNorm, PerRow, RmsNorm, UnitRmsNorm,
};
use furiosa_opt_kernels::ops::rotary::{Coefficients, Component, Rotary, SplitHalf};
use furiosa_opt_kernels::specialize::attention::{Flash, Strategy};
use furiosa_opt_kernels::tensor::form::Weight;
use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;

use super::super::{HostReader, HostTarget, ready_vec};
use crate::checkpoint::{
    Checkpoint, Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer,
    ZipOp,
};
use crate::tensor::{Dtype, dtype};

// RmsNorm

impl<Width: AxisName, const EPSILON: usize, Chips: M, Parameter: Footprint> Footprint
    for RmsNorm<Width, EPSILON, Chips, Parameter>
{
    const SIZE: usize = Parameter::SIZE;
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, Parameter: Load> Load
    for RmsNorm<Width, EPSILON, Chips, Parameter>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("weight", "weight", Parameter::load).map(Self::new))
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, Parameter: Transfer> Transfer
    for RmsNorm<Width, EPSILON, Chips, Parameter>
{
    type In<X: Memory> = RmsNorm<Width, EPSILON, Chips, Parameter::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("weight", |p| {
            Parameter::map::<From, To, O>(&from.weight, op, p)
        })
        .map(RmsNorm::new)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("weight", |p| {
            Parameter::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })
        .map(RmsNorm::new)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Parameter::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })
    }
}

// UnitRmsNorm

impl<Width: AxisName, const EPSILON: usize, Chips: M, T: Footprint> Footprint
    for UnitRmsNorm<Width, EPSILON, Chips, T>
{
    const SIZE: usize = T::SIZE;
}

impl<Width: AxisName, const EPSILON: usize, Chips: M + 'static, T> Load
    for UnitRmsNorm<Width, EPSILON, Chips, T>
where
    T: HostTarget<bf16, m![{ Chips }, { m![Width] }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("weight", "weight", |l| {
                Weight::<m![Width], Chips, T>::from_const(l, |_| {
                    Ok(ready_vec(vec![
                        bf16::from_f32(1.0);
                        Chips::SIZE * Width::SIZE
                    ]))
                })
            })
            .map(|ones| Self(RmsNorm::new(ones)))
        })
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, T: Transfer> Transfer
    for UnitRmsNorm<Width, EPSILON, Chips, T>
{
    type In<X: Memory> = UnitRmsNorm<Width, EPSILON, Chips, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("0", |p| {
            RmsNorm::<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>::map::<From, To, O>(
                &from.0, op, p,
            )
        })
        .map(UnitRmsNorm)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("0", |p| {
            RmsNorm::<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>::zip::<
                Base,
                Patch,
                Out,
                O,
            >(&base.0, &patch.0, op, p)
        })
        .map(UnitRmsNorm)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            RmsNorm::<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>::overwrite::<
                Target,
                Patch,
                O,
            >(&mut target.0, &patch.0, op, p)
        })
    }
}

// LayerNorm

impl<W: Footprint, Epsilon: Footprint, const EPSILON: usize> Footprint
    for LayerNorm<W, Epsilon, EPSILON>
{
    const SIZE: usize = W::SIZE + W::SIZE + Epsilon::SIZE;
}

impl<W: Load, Epsilon, const EPSILON: usize> Load for LayerNorm<W, Epsilon, EPSILON>
where
    Epsilon: HostTarget<f32, m![{ m![1] }, { m![1] }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", W::load))?;
            let bias = children.ask(l.field("bias", "bias", W::load))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            let epsilon = l.field("epsilon", "epsilon", |l| {
                Epsilon::from_const(l, |_| Ok(ready_vec(vec![f32::from_bits(EPSILON as u32)])))
            })?;
            Ok(Self::new(weight, bias, epsilon))
        })
    }
}

impl<W: Transfer, Epsilon: Transfer, const EPSILON: usize> Transfer
    for LayerNorm<W, Epsilon, EPSILON>
{
    type In<X: Memory> = LayerNorm<W::In<X>, Epsilon::In<X>, EPSILON>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| W::map::<From, To, O>(&from.weight, op, p))?;
        let bias = path.push("bias", |p| W::map::<From, To, O>(&from.bias, op, p))?;
        let epsilon = path.push("epsilon", |p| {
            Epsilon::map::<From, To, O>(&from.epsilon, op, p)
        })?;
        Ok(LayerNorm::new(weight, bias, epsilon))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            W::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            W::zip::<Base, Patch, Out, O>(&base.bias, &patch.bias, op, p)
        })?;
        let epsilon = path.push("epsilon", |p| {
            Epsilon::zip::<Base, Patch, Out, O>(&base.epsilon, &patch.epsilon, op, p)
        })?;
        Ok(LayerNorm::new(weight, bias, epsilon))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            W::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            W::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })?;
        path.push("epsilon", |p| {
            Epsilon::overwrite::<Target, Patch, O>(&mut target.epsilon, &patch.epsilon, op, p)
        })
    }
}

// AdaptiveRms

impl<Width: AxisName, const EPSILON: usize, Chips: M, T: Footprint> Footprint
    for AdaptiveRms<Width, EPSILON, Chips, T>
{
    const SIZE: usize = T::SIZE;
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, T: Load> Load
    for AdaptiveRms<Width, EPSILON, Chips, T>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("weight", "weight", Weight::<m![Width], Chips, T>::load)
                .map(|weight| Self { weight })
        })
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, T: Transfer> Transfer
    for AdaptiveRms<Width, EPSILON, Chips, T>
{
    type In<X: Memory> = AdaptiveRms<Width, EPSILON, Chips, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Weight::<m![Width], Chips, T>::map::<From, To, O>(&from.weight, op, p)
        })?;
        Ok(AdaptiveRms { weight })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            Weight::<m![Width], Chips, T>::zip::<Base, Patch, Out, O>(
                &base.weight,
                &patch.weight,
                op,
                p,
            )
        })?;
        Ok(AdaptiveRms { weight })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Weight::<m![Width], Chips, T>::overwrite::<Target, Patch, O>(
                &mut target.weight,
                &patch.weight,
                op,
                p,
            )
        })
    }
}

// FinalNorm

impl<Width: AxisName, const EPSILON: usize, Chips: M, T: Footprint> Footprint
    for FinalNorm<Width, EPSILON, Chips, T>
{
    const SIZE: usize = T::SIZE;
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, T: Load> Load
    for FinalNorm<Width, EPSILON, Chips, T>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("weight", "weight", Weight::<m![Width], Chips, T>::load)
                .map(|weight| Self { weight })
        })
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, T: Transfer> Transfer
    for FinalNorm<Width, EPSILON, Chips, T>
{
    type In<X: Memory> = FinalNorm<Width, EPSILON, Chips, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Weight::<m![Width], Chips, T>::map::<From, To, O>(&from.weight, op, p)
        })?;
        Ok(FinalNorm { weight })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            Weight::<m![Width], Chips, T>::zip::<Base, Patch, Out, O>(
                &base.weight,
                &patch.weight,
                op,
                p,
            )
        })?;
        Ok(FinalNorm { weight })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Weight::<m![Width], Chips, T>::overwrite::<Target, Patch, O>(
                &mut target.weight,
                &patch.weight,
                op,
                p,
            )
        })
    }
}

// PerRow

impl<Norm: Footprint> Footprint for PerRow<Norm> {
    const SIZE: usize = Norm::SIZE;
}

impl<Norm: Load> Load for PerRow<Norm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", Norm::load).map(Self))
    }
}

impl<Norm: Transfer> Transfer for PerRow<Norm> {
    type In<X: Memory> = PerRow<Norm::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("0", |p| Norm::map::<From, To, O>(&from.0, op, p))
            .map(PerRow)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("0", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })
        .map(PerRow)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

// Embedding

fn embedding_table<Vocabulary: AxisName, Hidden: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![Vocabulary, Hidden]>, LoadError> {
    loader.compare()?;
    // Check the tensor header before reading config so absent delta leaves stay cleanly optional.
    let (name, (dtype, shape)) = loader.header()?;
    let (config_name, tokens) = loader.config_value("vocab_size")?;
    let rows = tokens
        .as_u64()
        .and_then(|count| usize::try_from(count).ok())
        .filter(|count| (1..=Vocabulary::SIZE).contains(count))
        .ok_or_else(|| LoadError::InvalidData {
            name: config_name,
            reason: format!(
                "{tokens} is not a token count of at most {}",
                Vocabulary::SIZE
            ),
        })?;
    Checkpoint::admit_bf16(dtype, &name)?;
    if shape != [rows, Hidden::SIZE] {
        return Err(LoadError::InvalidData {
            name,
            reason: format!(
                "shape {shape:?}, the leaf holds the config's {rows} rows of {}",
                Hidden::SIZE
            ),
        });
    }
    let stored = loader
        .source()
        .tensor(&name)
        .expect("header found this tensor");
    Ok(Arc::new(move || {
        let view = stored.view(&name);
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
        HostTensor::try_from(HostBuffer::from_vec(table)).map_err(|error| LoadError::InvalidData {
            name: name.clone(),
            reason: error.to_string(),
        })
    }))
}

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, Parameter: Footprint> Footprint
    for Embedding<Vocabulary, Hidden, Chips, Parameter>
{
    const SIZE: usize = Parameter::SIZE;
}

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, Parameter> Load
    for Embedding<Vocabulary, Hidden, Chips, Parameter>
where
    Parameter: HostTarget<bf16, m![Vocabulary, Hidden]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("weight", "weight", |l| {
                Parameter::from_builder(l, embedding_table::<Vocabulary, Hidden>)
            })
            .map(Self::new)
        })
    }
}

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, Parameter: Transfer> Transfer
    for Embedding<Vocabulary, Hidden, Chips, Parameter>
{
    type In<X: Memory> = Embedding<Vocabulary, Hidden, Chips, Parameter::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("weight", |p| {
            Parameter::map::<From, To, O>(&from.weight, op, p)
        })
        .map(Embedding::new)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("weight", |p| {
            Parameter::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })
        .map(Embedding::new)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Parameter::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })
    }
}

// Factorized

impl<Table: Footprint> Footprint for Factorized<Table> {
    const SIZE: usize = Table::SIZE;
}

impl<Table: Load> Load for Factorized<Table> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("table", "", Table::load)
                .map(|table| Self { table })
        })
    }
}

impl<Table: Transfer> Transfer for Factorized<Table> {
    type In<X: Memory> = Factorized<Table::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let table = path.push("table", |p| Table::map::<From, To, O>(&from.table, op, p))?;
        Ok(Factorized { table })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let table = path.push("table", |p| {
            Table::zip::<Base, Patch, Out, O>(&base.table, &patch.table, op, p)
        })?;
        Ok(Factorized { table })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("table", |p| {
            Table::overwrite::<Target, Patch, O>(&mut target.table, &patch.table, op, p)
        })
    }
}

// Rotary

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Footprint
    for Rotary<Head, Rotated, D, Chips>
{
    const SIZE: usize = 0;
}

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Load
    for Rotary<Head, Rotated, D, Chips>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self::new()))
    }
}

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Transfer
    for Rotary<Head, Rotated, D, Chips>
{
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::new())
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::new())
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// SplitHalf (Footprint and Transfer only; decoder.rs owns config-derived TableIn Load)

impl<Head: AxisName, Frequency: Footprint> Footprint for SplitHalf<Head, Frequency> {
    const SIZE: usize = Frequency::SIZE;
}

impl<Head: AxisName, Frequency: Transfer> Transfer for SplitHalf<Head, Frequency> {
    type In<X: Memory> = SplitHalf<Head, Frequency::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let frequency = path.push("frequency", |p| {
            Frequency::map::<From, To, O>(&from.frequency, op, p)
        })?;
        Ok(SplitHalf {
            frequency,
            head: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let frequency = path.push("frequency", |p| {
            Frequency::zip::<Base, Patch, Out, O>(&base.frequency, &patch.frequency, op, p)
        })?;
        Ok(SplitHalf {
            frequency,
            head: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("frequency", |p| {
            Frequency::overwrite::<Target, Patch, O>(&mut target.frequency, &patch.frequency, op, p)
        })
    }
}

// Component

impl<T: Footprint> Footprint for Component<T> {
    const SIZE: usize = T::SIZE + T::SIZE;
}

impl<T: Load> Load for Component<T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let phase = children.ask(l.field("phase", "phase", T::load))?;
            let sign = children.ask(l.field("sign", "sign", T::load))?;
            children
                .node(phase.zip(sign))
                .map(|(phase, sign)| Self { phase, sign })
        })
    }
}

impl<T: Transfer> Transfer for Component<T> {
    type In<X: Memory> = Component<T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let phase = path.push("phase", |p| T::map::<From, To, O>(&from.phase, op, p))?;
        let sign = path.push("sign", |p| T::map::<From, To, O>(&from.sign, op, p))?;
        Ok(Component { phase, sign })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let phase = path.push("phase", |p| {
            T::zip::<Base, Patch, Out, O>(&base.phase, &patch.phase, op, p)
        })?;
        let sign = path.push("sign", |p| {
            T::zip::<Base, Patch, Out, O>(&base.sign, &patch.sign, op, p)
        })?;
        Ok(Component { phase, sign })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("phase", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.phase, &patch.phase, op, p)
        })?;
        path.push("sign", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.sign, &patch.sign, op, p)
        })
    }
}

// Coefficients

impl<Rotated: AxisName, Chips: M, T: Footprint> Footprint for Coefficients<Rotated, Chips, T> {
    const SIZE: usize = Component::<T>::SIZE + Component::<T>::SIZE + T::SIZE;
}

impl<Rotated: AxisName, Chips: M, T: Load> Load for Coefficients<Rotated, Chips, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let low = children.ask(l.field("low", "low", Component::<T>::load))?;
            let high = children.ask(l.field("high", "high", Component::<T>::load))?;
            let amplitude = children.ask(l.field("amplitude", "amplitude", T::load))?;
            let node = match (low, high, amplitude) {
                (Some(low), Some(high), Some(amplitude)) => Some(Self {
                    low,
                    high,
                    amplitude,
                    shape: PhantomData,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Rotated: AxisName, Chips: M, T: Transfer> Transfer for Coefficients<Rotated, Chips, T> {
    type In<X: Memory> = Coefficients<Rotated, Chips, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let low = path.push("low", |p| {
            Component::<T>::map::<From, To, O>(&from.low, op, p)
        })?;
        let high = path.push("high", |p| {
            Component::<T>::map::<From, To, O>(&from.high, op, p)
        })?;
        let amplitude = path.push("amplitude", |p| {
            T::map::<From, To, O>(&from.amplitude, op, p)
        })?;
        Ok(Coefficients {
            low,
            high,
            amplitude,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let low = path.push("low", |p| {
            Component::<T>::zip::<Base, Patch, Out, O>(&base.low, &patch.low, op, p)
        })?;
        let high = path.push("high", |p| {
            Component::<T>::zip::<Base, Patch, Out, O>(&base.high, &patch.high, op, p)
        })?;
        let amplitude = path.push("amplitude", |p| {
            T::zip::<Base, Patch, Out, O>(&base.amplitude, &patch.amplitude, op, p)
        })?;
        Ok(Coefficients {
            low,
            high,
            amplitude,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("low", |p| {
            Component::<T>::overwrite::<Target, Patch, O>(&mut target.low, &patch.low, op, p)
        })?;
        path.push("high", |p| {
            Component::<T>::overwrite::<Target, Patch, O>(&mut target.high, &patch.high, op, p)
        })?;
        path.push("amplitude", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.amplitude, &patch.amplitude, op, p)
        })
    }
}

// Attention

impl<Heads: Footprint, Scale: Footprint, const STRATEGY: Strategy, const FLASH: Flash> Footprint
    for Attention<Heads, Scale, STRATEGY, FLASH>
{
    const SIZE: usize = Heads::SIZE + Scale::SIZE;
}

impl<Heads: Load, Scale: Load, const STRATEGY: Strategy, const FLASH: Flash> Load
    for Attention<Heads, Scale, STRATEGY, FLASH>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let heads = children.ask(l.field("heads", "heads", Heads::load))?;
            let scale = children.ask(l.field("scale", "scale", Scale::load))?;
            children
                .node(heads.zip(scale))
                .map(|(heads, scale)| Self { heads, scale })
        })
    }
}

impl<Heads: Transfer, Scale: Transfer, const STRATEGY: Strategy, const FLASH: Flash> Transfer
    for Attention<Heads, Scale, STRATEGY, FLASH>
{
    type In<X: Memory> = Attention<Heads::In<X>, Scale::In<X>, STRATEGY, FLASH>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let heads = path.push("heads", |p| Heads::map::<From, To, O>(&from.heads, op, p))?;
        let scale = path.push("scale", |p| Scale::map::<From, To, O>(&from.scale, op, p))?;
        Ok(Attention { heads, scale })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let heads = path.push("heads", |p| {
            Heads::zip::<Base, Patch, Out, O>(&base.heads, &patch.heads, op, p)
        })?;
        let scale = path.push("scale", |p| {
            Scale::zip::<Base, Patch, Out, O>(&base.scale, &patch.scale, op, p)
        })?;
        Ok(Attention { heads, scale })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("heads", |p| {
            Heads::overwrite::<Target, Patch, O>(&mut target.heads, &patch.heads, op, p)
        })?;
        path.push("scale", |p| {
            Scale::overwrite::<Target, Patch, O>(&mut target.scale, &patch.scale, op, p)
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

impl<Head: AxisName, Chips: M + 'static, T> HostTarget<f32, m![{ Chips }, { m![Head] }]>
    for Weight<head::Replicated<Head>, Chips, T>
where
    T: HostTarget<bf16, m![{ Chips }, { head::Replicated<Head> }]>,
{
    fn from_builder(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        )
            -> Result<HostReader<f32, m![{ Chips }, { m![Head] }]>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_builder(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || {
                Ok(replicate_gain::<Head, Chips>(reader()?))
            }))
        })
        .map(Self::new)
    }

    fn from_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(
            &mut Loader<'_>,
        ) -> Result<HostReader<f32, m![{ Chips }, { m![Head] }]>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_const(loader, |l| {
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
) -> Result<HostReader<f32, m![{ Chips }, { m![Head] }]>, LoadError> {
    loader.compare()?;
    let (name, (dtype, shape)) = loader.header()?;
    let invalid = |reason| LoadError::InvalidData {
        name: name.clone(),
        reason,
    };
    if shape != [Head::SIZE] {
        return Err(invalid(format!(
            "shape {shape:?}, the leaf holds {:?}",
            [Head::SIZE]
        )));
    }
    if !matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
        return Err(invalid(format!(
            "stored as {dtype:?}, the leaf holds FP32 values"
        )));
    }
    let stored = loader
        .source()
        .tensor(&name)
        .expect("header found this tensor");
    Ok(Arc::new(move || {
        let view = stored.view(&name);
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
    Chips: M,
    Parameter: Footprint,
    Epsilon: Footprint,
    const EPSILON: usize,
    Rotated,
> Footprint for HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
{
    const SIZE: usize = Parameter::SIZE + Epsilon::SIZE;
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
    Parameter: HostTarget<f32, m![{ Chips }, { m![Head] }]>,
    Epsilon: HostTarget<f32, m![{ Chips }, { m![1] }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let weight = l.field("weight", "weight", |l| {
                Parameter::from_builder(l, head_gain::<Head, Rotated, Chips>)
            })?;
            let epsilon = l.field("epsilon", "epsilon", |l| {
                Epsilon::from_const(l, |_| {
                    Ok(ready_vec(vec![f32::from_bits(EPSILON as u32); Chips::SIZE]))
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

impl<
    Head: AxisName,
    Chips: M,
    Parameter: Transfer,
    Epsilon: Transfer,
    const EPSILON: usize,
    Rotated,
> Transfer for HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
{
    type In<X: Memory> = HeadNorm<Head, Chips, Parameter::In<X>, Epsilon::In<X>, EPSILON, Rotated>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Parameter::map::<From, To, O>(&from.weight, op, p)
        })?;
        let epsilon = path.push("epsilon", |p| {
            Epsilon::map::<From, To, O>(&from.epsilon, op, p)
        })?;
        Ok(HeadNorm {
            weight,
            epsilon,
            head: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            Parameter::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        let epsilon = path.push("epsilon", |p| {
            Epsilon::zip::<Base, Patch, Out, O>(&base.epsilon, &patch.epsilon, op, p)
        })?;
        Ok(HeadNorm {
            weight,
            epsilon,
            head: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Parameter::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("epsilon", |p| {
            Epsilon::overwrite::<Target, Patch, O>(&mut target.epsilon, &patch.epsilon, op, p)
        })
    }
}

// full::Projection

fn joint_qkv<
    In: AxisName,
    W: AxisName,
    Chips: M,
    Head: AxisName,
    Rotated: AxisName,
    const SOURCE: QkvSource,
>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![{ Chips }, { m![{ Symbol<Joint<W>> }, In] }]>, LoadError> {
    const { assert!(W::SIZE > 0 && In::SIZE > 0 && W::SIZE.is_multiple_of(Head::SIZE)) };
    loader.compare()?;
    let (name, (dtype, shape)) = loader.header()?;
    let invalid = |reason: String| LoadError::InvalidData {
        name: name.clone(),
        reason,
    };
    let rows = Joint::<W>::SIZE;
    let replicated = [rows, In::SIZE];
    let sharded = [Chips::SIZE * rows, In::SIZE];
    let shared = match (SOURCE, shape) {
        (QkvSource::Either | QkvSource::Replicated, stored) if stored == replicated => true,
        (QkvSource::Either | QkvSource::Sharded, stored) if stored == sharded => false,
        (_, stored) => {
            let expected = match SOURCE {
                QkvSource::Either => format!(
                    "the leaf holds {rows} rows of {} on each of {} chips",
                    In::SIZE,
                    Chips::SIZE
                ),
                QkvSource::Replicated => format!("expected replicated QKV shape {replicated:?}"),
                QkvSource::Sharded => format!("expected sharded QKV shape {sharded:?}"),
            };
            return Err(invalid(format!("shape {stored:?}, {expected}")));
        }
    };
    Checkpoint::admit_bf16(dtype, &name)?;
    let stored = loader
        .source()
        .tensor(&name)
        .expect("header found this tensor");
    Ok(Arc::new(move || {
        let view = stored.view(&name);
        let data = Checkpoint::bf16(&view, &name)?;
        let src: &[u8] = &data;
        let (heads, row) = (W::SIZE / Head::SIZE, In::SIZE * size_of::<bf16>());
        let fill = move |first: usize, image: &mut [u8]| {
            for head in 0..heads {
                for part in 0..3 {
                    for dim in 0..Head::SIZE {
                        let to = match part {
                            2 => dim,
                            _ => Rotary::<Head, Rotated>::paired(dim),
                        };
                        let from = (((first + head) * 3 + part) * Head::SIZE + dim) * row;
                        let at = ((part * heads + head) * Head::SIZE + to) * row;
                        image[at..][..row].copy_from_slice(&src[from..][..row]);
                    }
                }
            }
        };
        let chip_bytes = rows * row;
        let mut joint = vec![0_u8; Chips::SIZE * chip_bytes];
        if shared {
            let (first, rest) = joint.split_at_mut(chip_bytes);
            fill(0, first);
            for image in rest.chunks_exact_mut(chip_bytes) {
                image.copy_from_slice(first);
            }
        } else {
            joint
                .par_chunks_exact_mut(chip_bytes)
                .enumerate()
                .for_each(|(chip, image)| fill(chip * heads, image));
        }
        HostTensor::try_from(HostBuffer::from_vec(joint)).map_err(|error| LoadError::InvalidData {
            name: name.clone(),
            reason: error.to_string(),
        })
    }))
}

impl<L: Footprint, Head, Rotated, const SOURCE: QkvSource> Footprint
    for Projection<L, Head, Rotated, SOURCE>
{
    const SIZE: usize = L::SIZE;
}

impl<
    In: AxisName,
    W: AxisName,
    Chips: M + 'static,
    T,
    Head: AxisName,
    Rotated: AxisName,
    const SOURCE: QkvSource,
> Load for Projection<Linear<In, Joint<W>, Chips, T>, Head, Rotated, SOURCE>
where
    Linear<In, Joint<W>, Chips, T>:
        HostTarget<bf16, m![{ Chips }, { m![{ Symbol<Joint<W>> }, In] }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("0", "weight", |l| {
                Linear::<In, Joint<W>, Chips, T>::from_builder(
                    l,
                    joint_qkv::<In, W, Chips, Head, Rotated, SOURCE>,
                )
            })
            .map(Self::new)
        })
    }
}

impl<L: Transfer, Head, Rotated, const SOURCE: QkvSource> Transfer
    for Projection<L, Head, Rotated, SOURCE>
{
    type In<X: Memory> = Projection<L::In<X>, Head, Rotated, SOURCE>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("0", |p| L::map::<From, To, O>(&from.0, op, p))
            .map(Projection::new)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("0", |p| {
            L::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })
        .map(Projection::new)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            L::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

// full::UnitDivision

impl<Head: AxisName, const EPSILON: usize> Footprint for UnitDivision<Head, EPSILON> {
    const SIZE: usize = 0;
}

impl<Head: AxisName, const EPSILON: usize> Load for UnitDivision<Head, EPSILON> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self(PhantomData)))
    }
}

impl<Head: AxisName, const EPSILON: usize> Transfer for UnitDivision<Head, EPSILON> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// full::Joined

impl<P: Footprint> Footprint for FullJoined<P> {
    const SIZE: usize = P::SIZE;
}

impl<P: Load> Load for FullJoined<P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", P::load).map(Self))
    }
}

impl<P: Transfer> Transfer for FullJoined<P> {
    type In<X: Memory> = FullJoined<P::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("0", |p| P::map::<From, To, O>(&from.0, op, p))
            .map(FullJoined)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("0", |p| {
            P::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })
        .map(FullJoined)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            P::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

// gqa::causal::Causal

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Footprint for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    const SIZE: usize = 0;
}

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Load for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self::default()))
    }
}

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Transfer for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::default())
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::default())
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// attention::Split and attention::Packed

impl<Width, KvHeads, Groups, Head> Footprint for Split<Width, KvHeads, Groups, Head> {
    const SIZE: usize = 0;
}

impl<Width, KvHeads, Groups, Head> Load for Split<Width, KvHeads, Groups, Head> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self::new()))
    }
}

impl<Width, KvHeads, Groups, Head> Transfer for Split<Width, KvHeads, Groups, Head> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::new())
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::new())
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

fn join_packed<KvHeads: AxisName, S: M + 'static, D: MaterializableScalar>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<D, m![{ m![1] }, { S }]>, LoadError> {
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
        return Err(LoadError::Missing(missing));
    }
    let parts = names.map(|part| {
        let (stored_dtype, shape) = loader.source().header(&part).expect("checked above");
        (part, stored_dtype, shape)
    });
    let held = dtype::<D>().map_err(|error| LoadError::Unsupported {
        name: parts[0].0.clone(),
        reason: error.to_string(),
    })?;
    let width = parts[0].2.last().copied().unwrap_or(0);
    for (part, _, shape) in &parts {
        let invalid = |reason: String| LoadError::InvalidData {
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
        return Err(LoadError::InvalidData {
            name: parts[0].0.clone(),
            reason: format!(
                "{rows} rows of {width} joined, the leaf holds {} elements",
                <S as M>::SIZE
            ),
        });
    }
    for (part, stored_dtype, _) in &parts {
        match held {
            Dtype::BF16 => Checkpoint::admit_bf16(*stored_dtype, part)?,
            _ if *stored_dtype == held => {}
            _ => {
                return Err(LoadError::InvalidData {
                    name: part.clone(),
                    reason: format!("stored as {stored_dtype:?}, the leaf holds {held:?}"),
                });
            }
        }
    }
    let stored = parts.map(|(part, ..)| {
        let tensor = loader.source().tensor(&part).expect("header found tensor");
        (part, tensor)
    });
    Ok(Arc::new(move || {
        let views = stored.each_ref().map(|(part, tensor)| tensor.view(part));
        let data = views
            .iter()
            .zip(&stored)
            .map(|(view, (part, _))| match held {
                Dtype::BF16 => Checkpoint::bf16(view, part),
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
        HostTensor::try_from(HostBuffer::from_vec(joined)).map_err(|error| LoadError::InvalidData {
            name: stored[0].0.clone(),
            reason: error.to_string(),
        })
    }))
}

impl<KvHeads: AxisName, S: M + 'static, X: Memory, D: MaterializableScalar> Footprint
    for Packed<KvHeads, S, X, D>
where
    X::Tensor<D, m![1], S>: Footprint,
{
    const SIZE: usize = <X::Tensor<D, m![1], S>>::SIZE;
}

impl<KvHeads: AxisName, S: M + 'static, X: Memory, D: MaterializableScalar> Load
    for Packed<KvHeads, S, X, D>
where
    X::Tensor<D, m![1], S>: HostTarget<D, m![{ m![1] }, { S }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            <X::Tensor<D, m![1], S>>::from_builder(l, join_packed::<KvHeads, S, D>)
                .map(|tensor| Self(tensor, PhantomData))
        })
    }
}

impl<KvHeads: AxisName, S: M + 'static, D: MaterializableScalar> Transfer
    for Packed<KvHeads, S, Hbm, D>
{
    type In<X: Memory> = Packed<KvHeads, S, X, D>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        op.leaf::<D, m![1], S>(&from.0, path)
            .map(|tensor| Packed(tensor, PhantomData))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        op.leaf::<D, m![1], S>(&base.0, &patch.0, path)
            .map(|tensor| Packed(tensor, PhantomData))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        op.leaf::<D, m![1], S>(&mut target.0, &patch.0, path)
    }
}
