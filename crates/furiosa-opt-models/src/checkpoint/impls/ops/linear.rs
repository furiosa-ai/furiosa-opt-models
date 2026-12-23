//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for linear, split,
//! modulation, tiled NVFP4, and SwiGLU ops.

use std::marker::PhantomData;

use furiosa_opt_kernels::ops::linear::modulation::{self, HeadModulation, Modulations, ShiftScale};
use furiosa_opt_kernels::ops::linear::nvfp4::tiled::output::{self, Output};
use furiosa_opt_kernels::ops::linear::nvfp4::tiled::panels::{self, Panels};
use furiosa_opt_kernels::ops::linear::nvfp4::tiled::qkv::{self, QkvProjection};
use furiosa_opt_kernels::ops::linear::nvfp4::tiled::{Blocks, Scales, Weights, mlp};
use furiosa_opt_kernels::ops::linear::split::{
    Biased, Embedding, Frequency, Precise, ResidentEmbedding, TimeEmbedding,
};
use furiosa_opt_kernels::ops::linear::{Affine, Blocked, Linear, PerHead};
use furiosa_opt_kernels::ops::swiglu::{self, spans};
use furiosa_opt_kernels::tensor::form::split::{Sides, Stacked};
use furiosa_opt_kernels::tensor::form::{BlockScaled, Part, Weight, fp8, nvfp4};
use furiosa_opt_kernels::tensor::memory::{Hbm, Layered, Memory, StackedTensor};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;

use super::super::{
    HostReader, HostTarget, PairTarget, TripleTarget, form, ready_bytes, ready_vec,
};
use crate::checkpoint::quantization::{fp8_channels_bf16, fp8_folded, nvfp4_scales};
use crate::checkpoint::{
    Checkpoint, Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer,
    ZipOp,
};
use crate::tensor::{Dtype, Source};

// Affine

impl<Matrix: Footprint, Offset: Footprint> Footprint for Affine<Matrix, Offset> {
    const SIZE: usize = Matrix::SIZE + Offset::SIZE;
}

impl<Matrix: Load, Offset: Load> Load for Affine<Matrix, Offset> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", Matrix::load))?;
            let bias = children.ask(l.field("bias", "bias", Offset::load))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self { weight, bias })
        })
    }
}

impl<Matrix: Transfer, Offset: Transfer> Transfer for Affine<Matrix, Offset> {
    type In<X: Memory> = Affine<Matrix::In<X>, Offset::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Matrix::map::<From, To, O>(&from.weight, op, p)
        })?;
        let bias = path.push("bias", |p| Offset::map::<From, To, O>(&from.bias, op, p))?;
        Ok(Affine { weight, bias })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            Matrix::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            Offset::zip::<Base, Patch, Out, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(Affine { weight, bias })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Matrix::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            Offset::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

// Linear

impl<In: AxisName, Out: AxisName, Chips: M, T: Footprint> Footprint for Linear<In, Out, Chips, T> {
    const SIZE: usize = Affine::<T, ()>::SIZE;
}

impl<In: AxisName, Out: AxisName, Chips: M, T: Load> Load for Linear<In, Out, Chips, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("affine", "", Affine::<T, ()>::load)
                .map(|affine| Self {
                    affine,
                    shape: PhantomData,
                })
        })
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, T: Transfer> Transfer for Linear<In, Out, Chips, T> {
    type In<X: Memory> = Linear<In, Out, Chips, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let affine = path.push("affine", |p| {
            Affine::<T, ()>::map::<From, To, O>(&from.affine, op, p)
        })?;
        Ok(Linear {
            affine,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, OutTier: Memory, O: ZipOp<'a, Base, Patch, OutTier>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<OutTier>, LoadError> {
        let affine = path.push("affine", |p| {
            Affine::<T, ()>::zip::<Base, Patch, OutTier, O>(&base.affine, &patch.affine, op, p)
        })?;
        Ok(Linear {
            affine,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("affine", |p| {
            Affine::<T, ()>::overwrite::<Target, Patch, O>(&mut target.affine, &patch.affine, op, p)
        })
    }
}

// PerHead

impl<In: AxisName, Out: AxisName, H: AxisName, Chips: M, W: Footprint, B: Footprint> Footprint
    for PerHead<In, Out, H, Chips, W, B>
{
    const SIZE: usize = Affine::<W, B>::SIZE;
}

impl<In: AxisName, Out: AxisName, H: AxisName, Chips: M, W: Load, B: Load> Load
    for PerHead<In, Out, H, Chips, W, B>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("0", "", Affine::<W, B>::load)
                .map(|affine| Self(affine, PhantomData))
        })
    }
}

impl<In: AxisName, Out: AxisName, H: AxisName, Chips: M, W: Transfer, B: Transfer> Transfer
    for PerHead<In, Out, H, Chips, W, B>
{
    type In<X: Memory> = PerHead<In, Out, H, Chips, W::In<X>, B::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let affine = path.push("0", |p| Affine::<W, B>::map::<From, To, O>(&from.0, op, p))?;
        Ok(PerHead(affine, PhantomData))
    }

    fn zip<'a, Base: Memory, Patch: Memory, OutTier: Memory, O: ZipOp<'a, Base, Patch, OutTier>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<OutTier>, LoadError> {
        let affine = path.push("0", |p| {
            Affine::<W, B>::zip::<Base, Patch, OutTier, O>(&base.0, &patch.0, op, p)
        })?;
        Ok(PerHead(affine, PhantomData))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Affine::<W, B>::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

// Blocked

impl<L: Footprint, Block> Footprint for Blocked<L, Block> {
    const SIZE: usize = L::SIZE;
}

impl<L: Load, Block> Load for Blocked<L, Block> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("operation", "", L::load).map(|operation| Self {
                operation,
                block: PhantomData,
            })
        })
    }
}

impl<L: Transfer, Block> Transfer for Blocked<L, Block> {
    type In<X: Memory> = Blocked<L::In<X>, Block>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let operation = path.push("operation", |p| {
            L::map::<From, To, O>(&from.operation, op, p)
        })?;
        Ok(Blocked {
            operation,
            block: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let operation = path.push("operation", |p| {
            L::zip::<Base, Patch, Out, O>(&base.operation, &patch.operation, op, p)
        })?;
        Ok(Blocked {
            operation,
            block: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("operation", |p| {
            L::overwrite::<Target, Patch, O>(&mut target.operation, &patch.operation, op, p)
        })
    }
}

// split

fn split_parts(weight: &[f32]) -> (Vec<bf16>, Vec<bf16>) {
    weight
        .iter()
        .map(|&value| {
            let high = bf16::from_f32(value);
            (high, bf16::from_f32(value - high.to_f32()))
        })
        .unzip()
}

fn read_stored<In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<(Vec<f32>, Vec<f32>), LoadError> {
    let mut children = Children::default();
    let weight =
        children.ask(loader.field("weight", "weight", |l| l.floats(&[Out::SIZE, In::SIZE])))?;
    let bias = children.ask(loader.field("bias", "bias", |l| l.floats(&[Out::SIZE])))?;
    children.node(weight.zip(bias))
}

fn embedding_pair<In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<bf16, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>,
        HostReader<f32, m![Out]>,
    ),
    LoadError,
> {
    let (weight, bias) = read_stored::<In, Out>(loader)?;
    let (high, low) = split_parts(&weight);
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
    Ok((ready_vec(coefficients), ready_vec(bias)))
}

// split::Biased

impl<In: AxisName, Out: AxisName, X: M, Matrix: Footprint, Offset: Footprint> Footprint
    for Biased<In, Out, X, Matrix, Offset>
{
    const SIZE: usize = Matrix::SIZE + Offset::SIZE;
}

impl<In: AxisName, Out: AxisName, X: M, Matrix: Load, Offset: Load> Load
    for Biased<In, Out, X, Matrix, Offset>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "", Matrix::load))?;
            let bias = children.ask(l.field("bias", "bias", Offset::load))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self {
                weight,
                bias,
                shape: PhantomData,
            })
        })
    }
}

impl<In: AxisName, Out: AxisName, X: M, Matrix: Transfer, Offset: Transfer> Transfer
    for Biased<In, Out, X, Matrix, Offset>
{
    type In<T: Memory> = Biased<In, Out, X, Matrix::In<T>, Offset::In<T>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Matrix::map::<From, To, O>(&from.weight, op, p)
        })?;
        let bias = path.push("bias", |p| Offset::map::<From, To, O>(&from.bias, op, p))?;
        Ok(Biased {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, OutTier: Memory, O: ZipOp<'a, Base, Patch, OutTier>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<OutTier>, LoadError> {
        let weight = path.push("weight", |p| {
            Matrix::zip::<Base, Patch, OutTier, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            Offset::zip::<Base, Patch, OutTier, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(Biased {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Matrix::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            Offset::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

// split::Precise

impl<In: AxisName, Out: AxisName, X: M, Matrix: Footprint, Offset: Footprint> Footprint
    for Precise<In, Out, X, Matrix, Offset>
{
    const SIZE: usize = Matrix::SIZE + Offset::SIZE;
}

impl<In: AxisName, Out: AxisName, X: M + 'static, Matrix, Offset> Load
    for Precise<In, Out, X, Matrix, Offset>
where
    (Matrix, Offset): PairTarget<bf16, m![{ Symbol<Stacked<Out>> }, In], f32, m![Out]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let (weight, bias) = <(Matrix, Offset)>::from_pair(loader, |l| {
            let (weight, bias) = read_stored::<In, Out>(l)?;
            let (high, low) = split_parts(&weight);
            Ok((ready_vec([high, low].concat()), ready_vec(bias)))
        })?;
        Ok(Self {
            weight,
            bias,
            shape: PhantomData,
        })
    }
}

impl<In: AxisName, Out: AxisName, X: M, Matrix: Transfer, Offset: Transfer> Transfer
    for Precise<In, Out, X, Matrix, Offset>
{
    type In<T: Memory> = Precise<In, Out, X, Matrix::In<T>, Offset::In<T>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Matrix::map::<From, To, O>(&from.weight, op, p)
        })?;
        let bias = path.push("bias", |p| Offset::map::<From, To, O>(&from.bias, op, p))?;
        Ok(Precise {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, OutTier: Memory, O: ZipOp<'a, Base, Patch, OutTier>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<OutTier>, LoadError> {
        let weight = path.push("weight", |p| {
            Matrix::zip::<Base, Patch, OutTier, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            Offset::zip::<Base, Patch, OutTier, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(Precise {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Matrix::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            Offset::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

// split::Embedding

impl<In: AxisName, Out: AxisName, X: M, Matrix: Footprint, Offset: Footprint> Footprint
    for Embedding<In, Out, X, Matrix, Offset>
{
    const SIZE: usize = Matrix::SIZE + Offset::SIZE;
}

impl<In: AxisName, Out: AxisName, X: M + 'static, Matrix, Offset> Load
    for Embedding<In, Out, X, Matrix, Offset>
where
    (Matrix, Offset):
        PairTarget<bf16, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }], f32, m![Out]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let (weight, bias) = <(Matrix, Offset)>::from_pair(loader, embedding_pair::<In, Out>)?;
        Ok(Self {
            weight,
            bias,
            shape: PhantomData,
        })
    }
}

impl<In: AxisName, Out: AxisName, X: M, Matrix: Transfer, Offset: Transfer> Transfer
    for Embedding<In, Out, X, Matrix, Offset>
{
    type In<T: Memory> = Embedding<In, Out, X, Matrix::In<T>, Offset::In<T>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Matrix::map::<From, To, O>(&from.weight, op, p)
        })?;
        let bias = path.push("bias", |p| Offset::map::<From, To, O>(&from.bias, op, p))?;
        Ok(Embedding {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, OutTier: Memory, O: ZipOp<'a, Base, Patch, OutTier>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<OutTier>, LoadError> {
        let weight = path.push("weight", |p| {
            Matrix::zip::<Base, Patch, OutTier, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            Offset::zip::<Base, Patch, OutTier, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(Embedding {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Matrix::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            Offset::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

// split::ResidentEmbedding

impl<In: AxisName, Out: AxisName, X: M, Matrix: Footprint, Offset: Footprint> Footprint
    for ResidentEmbedding<In, Out, X, Matrix, Offset>
{
    const SIZE: usize = Matrix::SIZE + Offset::SIZE;
}

impl<In: AxisName, Out: AxisName, X: M + 'static, Matrix, Offset> Load
    for ResidentEmbedding<In, Out, X, Matrix, Offset>
where
    (Matrix, Offset):
        PairTarget<bf16, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }], f32, m![Out]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let (weight, bias) = <(Matrix, Offset)>::from_pair(loader, embedding_pair::<In, Out>)?;
        Ok(Self {
            weight,
            bias,
            shape: PhantomData,
        })
    }
}

impl<In: AxisName, Out: AxisName, X: M, Matrix: Transfer, Offset: Transfer> Transfer
    for ResidentEmbedding<In, Out, X, Matrix, Offset>
{
    type In<T: Memory> = ResidentEmbedding<In, Out, X, Matrix::In<T>, Offset::In<T>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Matrix::map::<From, To, O>(&from.weight, op, p)
        })?;
        let bias = path.push("bias", |p| Offset::map::<From, To, O>(&from.bias, op, p))?;
        Ok(ResidentEmbedding {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, OutTier: Memory, O: ZipOp<'a, Base, Patch, OutTier>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<OutTier>, LoadError> {
        let weight = path.push("weight", |p| {
            Matrix::zip::<Base, Patch, OutTier, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            Offset::zip::<Base, Patch, OutTier, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(ResidentEmbedding {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Matrix::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            Offset::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

// split::TimeEmbedding

impl<
    Hidden: AxisName,
    Out: AxisName,
    X: M,
    First: Footprint,
    Second: Footprint,
    Frequencies: Footprint,
> Footprint for TimeEmbedding<Hidden, Out, X, First, Second, Frequencies>
{
    const SIZE: usize = Frequencies::SIZE + First::SIZE + Second::SIZE;
}

impl<Hidden: AxisName, Out: AxisName, X: M + 'static, First, Second, Frequencies> Load
    for TimeEmbedding<Hidden, Out, X, First, Second, Frequencies>
where
    First: Load,
    Second: Load,
    Frequencies: HostTarget<f32, m![Frequency]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let first = children.ask(l.field("first", "", First::load))?;
            let second = children.ask(l.field("second", "", Second::load))?;
            let (first, second) = children.node(first.zip(second))?;
            let frequencies = l.field("frequencies", "frequencies", |l| {
                Frequencies::from_const(l, |_| {
                    let values: Vec<f32> = (0..Frequency::SIZE)
                        .map(|j| (-(10000f32.ln()) * j as f32 / Frequency::SIZE as f32).exp())
                        .collect();
                    Ok(ready_vec(values))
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

impl<
    Hidden: AxisName,
    Out: AxisName,
    X: M,
    First: Transfer,
    Second: Transfer,
    Frequencies: Transfer,
> Transfer for TimeEmbedding<Hidden, Out, X, First, Second, Frequencies>
{
    type In<T: Memory> =
        TimeEmbedding<Hidden, Out, X, First::In<T>, Second::In<T>, Frequencies::In<T>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let frequencies = path.push("frequencies", |p| {
            Frequencies::map::<From, To, O>(&from.frequencies, op, p)
        })?;
        let first = path.push("first", |p| First::map::<From, To, O>(&from.first, op, p))?;
        let second = path.push("second", |p| {
            Second::map::<From, To, O>(&from.second, op, p)
        })?;
        Ok(TimeEmbedding {
            frequencies,
            first,
            second,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, OutTier: Memory, O: ZipOp<'a, Base, Patch, OutTier>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<OutTier>, LoadError> {
        let frequencies = path.push("frequencies", |p| {
            Frequencies::zip::<Base, Patch, OutTier, O>(
                &base.frequencies,
                &patch.frequencies,
                op,
                p,
            )
        })?;
        let first = path.push("first", |p| {
            First::zip::<Base, Patch, OutTier, O>(&base.first, &patch.first, op, p)
        })?;
        let second = path.push("second", |p| {
            Second::zip::<Base, Patch, OutTier, O>(&base.second, &patch.second, op, p)
        })?;
        Ok(TimeEmbedding {
            frequencies,
            first,
            second,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("frequencies", |p| {
            Frequencies::overwrite::<Target, Patch, O>(
                &mut target.frequencies,
                &patch.frequencies,
                op,
                p,
            )
        })?;
        path.push("first", |p| {
            First::overwrite::<Target, Patch, O>(&mut target.first, &patch.first, op, p)
        })?;
        path.push("second", |p| {
            Second::overwrite::<Target, Patch, O>(&mut target.second, &patch.second, op, p)
        })
    }
}

// modulation

fn widened_reader<R: AxisName, C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ C }, { m![{ Symbol<R> }, 1 # 8] }]>, LoadError> {
    let bias = loader.floats(&[R::SIZE])?;
    let lanes: Vec<f32> = bias
        .into_iter()
        .flat_map(|value| [value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .collect();
    Ok(ready_vec(lanes.repeat(C::SIZE)))
}

fn shares<W: AxisName, L: AxisName, Chips: M, V: Copy + Default + Send + Sync>(
    stored: &[V],
    row: usize,
) -> Vec<V> {
    const {
        assert!(
            W::SIZE > 0 && L::SIZE > 0 && (L::SIZE == W::SIZE || Chips::SIZE * L::SIZE == W::SIZE)
        );
    }
    let part = L::SIZE * row;
    let chip_len = stored.chunks_exact(W::SIZE * row).len() * part;
    let mut out = vec![V::default(); Chips::SIZE * chip_len];
    if chip_len == 0 {
        return out;
    }
    out.par_chunks_exact_mut(chip_len)
        .enumerate()
        .for_each(|(chip, dst)| {
            let start = if L::SIZE == W::SIZE { 0 } else { chip * part };
            for (src, to) in stored
                .chunks_exact(W::SIZE * row)
                .zip(dst.chunks_exact_mut(part))
            {
                to.copy_from_slice(&src[start..][..part]);
            }
        });
    out
}

fn modulation_weight<In: AxisName, W: AxisName, Chips: M + 'static, L: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![{ Chips }, { m![{ Symbol<Modulations<L>> }, In] }]>, LoadError> {
    let (name, view) = loader.tensor()?;
    let shape = [Modulations::<W>::SIZE, In::SIZE];
    let float = matches!(view.dtype(), Dtype::BF16 | Dtype::F32);
    if !float || view.shape() != shape {
        return Err(LoadError::InvalidData {
            name,
            reason: format!(
                "{:?} of shape {:?}, the leaf holds BF16 of shape {shape:?}",
                view.dtype(),
                view.shape()
            ),
        });
    }
    let stored = Checkpoint::bf16(&view, &name)?;
    let rows = shares::<W, L, Chips, u8>(&stored, In::SIZE * size_of::<bf16>());
    Ok(ready_bytes(name, rows))
}

fn modulation_bias<W: AxisName, Chips: M + 'static, L: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ Chips }, { m![{ Symbol<Modulations<L>> }, 1 # 8] }]>, LoadError> {
    let bias = loader.floats(&[Modulations::<W>::SIZE])?;
    let lanes: Vec<f32> = shares::<W, L, Chips, f32>(&bias, 1)
        .into_iter()
        .flat_map(|value| [value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .collect();
    Ok(ready_vec(lanes))
}

// modulation::HeadModulation

impl<In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M, T: Footprint, B: Footprint>
    Footprint for HeadModulation<In, W, TIMESTEP, Chips, T, B>
{
    const SIZE: usize = T::SIZE + B::SIZE;
}

impl<In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M + 'static, T, B> Load
    for HeadModulation<In, W, TIMESTEP, Chips, T, B>
where
    T: Load,
    B: HostTarget<f32, m![{ Chips }, { m![{ Symbol<ShiftScale<W>> }, 1 # 8] }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", T::load))?;
            let bias = children.ask(l.field("bias", "bias", |l| {
                B::from_builder(l, widened_reader::<ShiftScale<W>, Chips>)
            }))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self {
                weight,
                bias,
                shape: PhantomData,
            })
        })
    }
}

impl<In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M, T: Transfer, B: Transfer> Transfer
    for HeadModulation<In, W, TIMESTEP, Chips, T, B>
{
    type In<X: Memory> = HeadModulation<In, W, TIMESTEP, Chips, T::In<X>, B::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| T::map::<From, To, O>(&from.weight, op, p))?;
        let bias = path.push("bias", |p| B::map::<From, To, O>(&from.bias, op, p))?;
        Ok(HeadModulation {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            T::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            B::zip::<Base, Patch, Out, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(HeadModulation {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

// modulation::Projection

impl<In: AxisName, W: AxisName, Chips: M, L: AxisName, T: Footprint, B: Footprint> Footprint
    for modulation::Projection<In, W, Chips, L, T, B>
{
    const SIZE: usize = T::SIZE + B::SIZE;
}

impl<In: AxisName, W: AxisName, Chips: M + 'static, L: AxisName, T, B> Load
    for modulation::Projection<In, W, Chips, L, T, B>
where
    T: HostTarget<bf16, m![{ Chips }, { m![{ Symbol<Modulations<L>> }, In] }]>,
    B: HostTarget<f32, m![{ Chips }, { m![{ Symbol<Modulations<L>> }, 1 # 8] }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", |l| {
                T::from_builder(l, modulation_weight::<In, W, Chips, L>)
            }))?;
            let bias = children.ask(l.field("bias", "bias", |l| {
                B::from_builder(l, modulation_bias::<W, Chips, L>)
            }))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self {
                weight,
                bias,
                shape: PhantomData,
            })
        })
    }
}

impl<In: AxisName, W: AxisName, Chips: M, L: AxisName, T: Transfer, B: Transfer> Transfer
    for modulation::Projection<In, W, Chips, L, T, B>
{
    type In<X: Memory> = modulation::Projection<In, W, Chips, L, T::In<X>, B::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| T::map::<From, To, O>(&from.weight, op, p))?;
        let bias = path.push("bias", |p| B::map::<From, To, O>(&from.bias, op, p))?;
        Ok(modulation::Projection {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            T::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            B::zip::<Base, Patch, Out, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(modulation::Projection {
            weight,
            bias,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

// nvfp4::tiled::Blocks

fn tiled_blocks_reader<I: AxisName, O: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![O, I / 16]>, LoadError> {
    let (name, tensor) = loader.tensor()?;
    let invalid = |reason| LoadError::InvalidData {
        name: name.clone(),
        reason,
    };
    if tensor.dtype() != Dtype::F8_E4M3 || tensor.shape() != [O::SIZE, I::SIZE / 16] {
        return Err(invalid(format!(
            "expected F8_E4M3 [{}, {}]",
            O::SIZE,
            I::SIZE / 16
        )));
    }
    if tensor.data().iter().any(|&v| v & 0x7f == 0x7f || v > 0x80) {
        return Err(invalid(
            "block scales must be finite and nonnegative".into(),
        ));
    }
    Ok(ready_bytes(name, tensor.data().to_vec()))
}

impl<I: AxisName, O: AxisName, B: M + 'static, X: Memory> Footprint for Blocks<I, O, B, X>
where
    X::Tensor<f8e4m3, Chip, B>: Footprint,
{
    const SIZE: usize = <X::Tensor<f8e4m3, Chip, B> as Footprint>::SIZE;
}

impl<I: AxisName, O: AxisName, B: M + 'static, X: Memory> Load for Blocks<I, O, B, X>
where
    X::Tensor<f8e4m3, Chip, B>: HostTarget<f8e4m3, m![O, I / 16]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let tensor =
            <X::Tensor<f8e4m3, Chip, B>>::from_builder(loader, tiled_blocks_reader::<I, O>)?;
        Ok(Self {
            tensor,
            shape: PhantomData,
        })
    }
}

impl<I: AxisName, O: AxisName, B: M + 'static> Transfer for Blocks<I, O, B, Hbm> {
    type In<X: Memory> = Blocks<I, O, B, X>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let tensor = path.push("tensor", |p| {
            <HbmTensor<f8e4m3, Chip, B> as Transfer>::map::<From, To, Op>(&from.tensor, op, p)
        })?;
        Ok(Blocks {
            tensor,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let tensor = path.push("tensor", |p| {
            <HbmTensor<f8e4m3, Chip, B> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.tensor,
                &patch.tensor,
                op,
                p,
            )
        })?;
        Ok(Blocks {
            tensor,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("tensor", |p| {
            <HbmTensor<f8e4m3, Chip, B> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.tensor,
                &patch.tensor,
                op,
                p,
            )
        })
    }
}

impl<I: AxisName, O: AxisName, B: M + 'static, const N: usize> Transfer
    for Blocks<I, O, B, Layered<N, Hbm>>
{
    type In<X: Memory> = Blocks<I, O, B, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let tensor = path.push("tensor", |p| {
            <StackedTensor<f8e4m3, Chip, B, N> as Transfer>::map::<From, To, Op>(
                &from.tensor,
                op,
                p,
            )
        })?;
        Ok(Blocks {
            tensor,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let tensor = path.push("tensor", |p| {
            <StackedTensor<f8e4m3, Chip, B, N> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.tensor,
                &patch.tensor,
                op,
                p,
            )
        })?;
        Ok(Blocks {
            tensor,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("tensor", |p| {
            <StackedTensor<f8e4m3, Chip, B, N> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.tensor,
                &patch.tensor,
                op,
                p,
            )
        })
    }
}

// nvfp4::tiled::Scales

fn tiled_scale_reader(loader: &mut Loader<'_>) -> Result<HostReader<f32, m![1 # 8]>, LoadError> {
    let [_, output] = nvfp4_scales(loader, ["input_scale", "weight_scale_2"])?;
    Ok(ready_vec(vec![output, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
}

impl<X: Memory> Footprint for Scales<X>
where
    nvfp4::Held<X>: Footprint,
{
    const SIZE: usize = <nvfp4::Held<X> as Footprint>::SIZE;
}

impl<X: Memory> Load for Scales<X>
where
    nvfp4::Held<X>: HostTarget<f32, m![1 # 8]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let output = l.field("output", "", |l| {
                nvfp4::Held::<X>::from_builder(l, tiled_scale_reader)
            })?;
            Ok(Self { output })
        })
    }
}

impl Transfer for Scales<Hbm> {
    type In<X: Memory> = Scales<X>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let output = path.push("output", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Transfer>::map::<From, To, Op>(&from.output, op, p)
        })?;
        Ok(Scales { output })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let output = path.push("output", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.output,
                &patch.output,
                op,
                p,
            )
        })?;
        Ok(Scales { output })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("output", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.output,
                &patch.output,
                op,
                p,
            )
        })
    }
}

impl<const N: usize> Transfer for Scales<Layered<N, Hbm>> {
    type In<X: Memory> = Scales<Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let output = path.push("output", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Transfer>::map::<From, To, Op>(
                &from.output,
                op,
                p,
            )
        })?;
        Ok(Scales { output })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let output = path.push("output", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.output,
                &patch.output,
                op,
                p,
            )
        })?;
        Ok(Scales { output })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("output", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.output,
                &patch.output,
                op,
                p,
            )
        })
    }
}

// nvfp4::tiled::Weights

impl<I: AxisName, O: AxisName, W, B: M + 'static, X: Memory> Load
    for BlockScaled<
        I,
        O,
        f4e2m1,
        f8e4m3,
        nvfp4::Scales<I, O>,
        Scales<X>,
        Chip,
        W,
        Blocks<I, O, B, X>,
    >
where
    W: HostTarget<f4e2m1, m![{ Chip }, { m![O, I] }]>,
    Blocks<I, O, B, X>: Load,
    Scales<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", |l| {
                W::from_builder(l, form::nvfp4_code_reader::<Chip, I, O>)
            }))?;
            let weight_scale = children.ask(l.field(
                "weight_scale",
                "weight_scale",
                Blocks::<I, O, B, X>::load,
            ))?;
            let contract = children.ask(l.field("contract", "", Scales::<X>::load))?;
            let ((weight, weight_scale), contract) =
                children.node(weight.zip(weight_scale).zip(contract))?;
            Ok(BlockScaled {
                weight,
                weight_scale,
                contract,
                shape: PhantomData,
            })
        })
    }
}

// nvfp4::tiled::QkvProjection

impl<H: AxisName, O: AxisName, X: Memory> Footprint for QkvProjection<H, O, X>
where
    Weights<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, X>: Footprint,
{
    const SIZE: usize =
        <Weights<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, X> as Footprint>::SIZE;
}

impl<H: AxisName, O: AxisName, X: Memory> Load for QkvProjection<H, O, X>
where
    Weights<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field(
                "weights",
                "",
                Weights::<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, X>::load,
            )
            .map(|weights| Self { weights })
        })
    }
}

impl<H: AxisName, O: AxisName> Transfer for QkvProjection<H, O, Hbm> {
    type In<X: Memory> = QkvProjection<H, O, X>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, Hbm> as Transfer>::map::<
                From,
                To,
                Op,
            >(&from.weights, op, p)
        })?;
        Ok(QkvProjection { weights })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, Hbm> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.weights, &patch.weights, op, p)
        })?;
        Ok(QkvProjection { weights })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weights", |p| {
            <Weights<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, Hbm> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.weights, &patch.weights, op, p)
        })
    }
}

impl<H: AxisName, O: AxisName, const N: usize> Transfer for QkvProjection<H, O, Layered<N, Hbm>> {
    type In<X: Memory> = QkvProjection<H, O, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, Layered<N, Hbm>> as Transfer>::map::<
                From,
                To,
                Op,
            >(&from.weights, op, p)
        })?;
        Ok(QkvProjection { weights })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, Layered<N, Hbm>> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.weights, &patch.weights, op, p)
        })?;
        Ok(QkvProjection { weights })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weights", |p| {
            <Weights<H, O, qkv::Stored<H, O>, qkv::StoredScales<H, O>, Layered<N, Hbm>> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.weights, &patch.weights, op, p)
        })
    }
}

// nvfp4::tiled::Panels

impl<I: AxisName, O: AxisName, X: Memory> Footprint for Panels<I, O, X>
where
    Weights<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, X>: Footprint,
{
    const SIZE: usize =
        <Weights<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, X> as Footprint>::SIZE;
}

impl<I: AxisName, O: AxisName, X: Memory> Load for Panels<I, O, X>
where
    Weights<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field(
                "weights",
                "",
                Weights::<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, X>::load,
            )
            .map(|weights| Self { weights })
        })
    }
}

impl<I: AxisName, O: AxisName> Transfer for Panels<I, O, Hbm> {
    type In<X: Memory> = Panels<I, O, X>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, Hbm> as Transfer>::map::<
                From,
                To,
                Op,
            >(&from.weights, op, p)
        })?;
        Ok(Panels { weights })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, Hbm> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.weights, &patch.weights, op, p)
        })?;
        Ok(Panels { weights })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weights", |p| {
            <Weights<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, Hbm> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.weights, &patch.weights, op, p)
        })
    }
}

impl<I: AxisName, O: AxisName, const N: usize> Transfer for Panels<I, O, Layered<N, Hbm>> {
    type In<X: Memory> = Panels<I, O, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, Layered<N, Hbm>> as Transfer>::map::<
                From,
                To,
                Op,
            >(&from.weights, op, p)
        })?;
        Ok(Panels { weights })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, Layered<N, Hbm>> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.weights, &patch.weights, op, p)
        })?;
        Ok(Panels { weights })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weights", |p| {
            <Weights<I, O, panels::Stored<I, O>, panels::StoredScales<I, O>, Layered<N, Hbm>> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.weights, &patch.weights, op, p)
        })
    }
}

// nvfp4::tiled::Output

impl<I: AxisName, O: AxisName, X: Memory> Footprint for Output<I, O, X>
where
    Weights<I, O, output::Stored<I, O>, output::StoredScales<I, O>, X>: Footprint,
{
    const SIZE: usize =
        <Weights<I, O, output::Stored<I, O>, output::StoredScales<I, O>, X> as Footprint>::SIZE;
}

impl<I: AxisName, O: AxisName, X: Memory> Load for Output<I, O, X>
where
    Weights<I, O, output::Stored<I, O>, output::StoredScales<I, O>, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field(
                "weights",
                "",
                Weights::<I, O, output::Stored<I, O>, output::StoredScales<I, O>, X>::load,
            )
            .map(|weights| Self { weights })
        })
    }
}

impl<I: AxisName, O: AxisName> Transfer for Output<I, O, Hbm> {
    type In<X: Memory> = Output<I, O, X>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<I, O, output::Stored<I, O>, output::StoredScales<I, O>, Hbm> as Transfer>::map::<
                From,
                To,
                Op,
            >(&from.weights, op, p)
        })?;
        Ok(Output { weights })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<I, O, output::Stored<I, O>, output::StoredScales<I, O>, Hbm> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.weights, &patch.weights, op, p)
        })?;
        Ok(Output { weights })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weights", |p| {
            <Weights<I, O, output::Stored<I, O>, output::StoredScales<I, O>, Hbm> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.weights, &patch.weights, op, p)
        })
    }
}

impl<I: AxisName, O: AxisName, const N: usize> Transfer for Output<I, O, Layered<N, Hbm>> {
    type In<X: Memory> = Output<I, O, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<I, O, output::Stored<I, O>, output::StoredScales<I, O>, Layered<N, Hbm>> as Transfer>::map::<
                From,
                To,
                Op,
            >(&from.weights, op, p)
        })?;
        Ok(Output { weights })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<I, O, output::Stored<I, O>, output::StoredScales<I, O>, Layered<N, Hbm>> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.weights, &patch.weights, op, p)
        })?;
        Ok(Output { weights })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weights", |p| {
            <Weights<I, O, output::Stored<I, O>, output::StoredScales<I, O>, Layered<N, Hbm>> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.weights, &patch.weights, op, p)
        })
    }
}

// nvfp4::tiled::mlp::Down

impl<I: AxisName, O: AxisName, X: Memory> Footprint for mlp::Down<I, O, X>
where
    Weights<I, O, mlp::down::Stored<I, O>, mlp::down::StoredScales<I, O>, X>: Footprint,
{
    const SIZE: usize =
        <Weights<I, O, mlp::down::Stored<I, O>, mlp::down::StoredScales<I, O>, X> as Footprint>::SIZE;
}

impl<I: AxisName, O: AxisName, X: Memory> Load for mlp::Down<I, O, X>
where
    Weights<I, O, mlp::down::Stored<I, O>, mlp::down::StoredScales<I, O>, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field(
                "weights",
                "",
                Weights::<I, O, mlp::down::Stored<I, O>, mlp::down::StoredScales<I, O>, X>::load,
            )
            .map(|weights| Self { weights })
        })
    }
}

impl<I: AxisName, O: AxisName> Transfer for mlp::Down<I, O, Hbm> {
    type In<X: Memory> = mlp::Down<I, O, X>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<I, O, mlp::down::Stored<I, O>, mlp::down::StoredScales<I, O>, Hbm> as Transfer>::map::<
                From,
                To,
                Op,
            >(&from.weights, op, p)
        })?;
        Ok(mlp::Down { weights })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<I, O, mlp::down::Stored<I, O>, mlp::down::StoredScales<I, O>, Hbm> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.weights, &patch.weights, op, p)
        })?;
        Ok(mlp::Down { weights })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weights", |p| {
            <Weights<I, O, mlp::down::Stored<I, O>, mlp::down::StoredScales<I, O>, Hbm> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.weights, &patch.weights, op, p)
        })
    }
}

impl<I: AxisName, O: AxisName, const N: usize> Transfer for mlp::Down<I, O, Layered<N, Hbm>> {
    type In<X: Memory> = mlp::Down<I, O, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<
                    I,
                    O,
                    mlp::down::Stored<I, O>,
                    mlp::down::StoredScales<I, O>,
                    Layered<N, Hbm>,
                > as Transfer>::map::<From, To, Op>(&from.weights, op, p)
        })?;
        Ok(mlp::Down { weights })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weights = path.push("weights", |p| {
            <Weights<
                    I,
                    O,
                    mlp::down::Stored<I, O>,
                    mlp::down::StoredScales<I, O>,
                    Layered<N, Hbm>,
                > as Transfer>::zip::<Base, Patch, Out, Op>(
                    &base.weights, &patch.weights, op, p
                )
        })?;
        Ok(mlp::Down { weights })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weights", |p| {
            <Weights<I, O, mlp::down::Stored<I, O>, mlp::down::StoredScales<I, O>, Layered<N, Hbm>> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.weights, &patch.weights, op, p)
        })
    }
}

// nvfp4::tiled::mlp::Mlp

impl<H: AxisName, I: AxisName, X: Memory> Footprint for mlp::Mlp<H, I, X>
where
    Panels<H, I, X>: Footprint,
    mlp::Down<I, H, X>: Footprint,
{
    const SIZE: usize =
        Panels::<H, I, X>::SIZE + Panels::<H, I, X>::SIZE + mlp::Down::<I, H, X>::SIZE;
}

impl<H: AxisName, I: AxisName, X: Memory> Load for mlp::Mlp<H, I, X>
where
    Panels<H, I, X>: Load,
    mlp::Down<I, H, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let gate_proj = children.ask(l.field("gate_proj", "gate_proj", Panels::load))?;
            let up_proj = children.ask(l.field("up_proj", "up_proj", Panels::load))?;
            let down_proj = children.ask(l.field("down_proj", "down_proj", mlp::Down::load))?;
            let ((gate_proj, up_proj), down_proj) =
                children.node(gate_proj.zip(up_proj).zip(down_proj))?;
            Ok(Self {
                gate_proj,
                up_proj,
                down_proj,
            })
        })
    }
}

impl<H: AxisName, I: AxisName> Transfer for mlp::Mlp<H, I, Hbm> {
    type In<X: Memory> = mlp::Mlp<H, I, X>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let gate_proj = path.push("gate_proj", |p| {
            <Panels<H, I, Hbm> as Transfer>::map::<From, To, Op>(&from.gate_proj, op, p)
        })?;
        let up_proj = path.push("up_proj", |p| {
            <Panels<H, I, Hbm> as Transfer>::map::<From, To, Op>(&from.up_proj, op, p)
        })?;
        let down_proj = path.push("down_proj", |p| {
            <mlp::Down<I, H, Hbm> as Transfer>::map::<From, To, Op>(&from.down_proj, op, p)
        })?;
        Ok(mlp::Mlp {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let gate_proj = path.push("gate_proj", |p| {
            <Panels<H, I, Hbm> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.gate_proj,
                &patch.gate_proj,
                op,
                p,
            )
        })?;
        let up_proj = path.push("up_proj", |p| {
            <Panels<H, I, Hbm> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.up_proj,
                &patch.up_proj,
                op,
                p,
            )
        })?;
        let down_proj = path.push("down_proj", |p| {
            <mlp::Down<I, H, Hbm> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.down_proj,
                &patch.down_proj,
                op,
                p,
            )
        })?;
        Ok(mlp::Mlp {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("gate_proj", |p| {
            <Panels<H, I, Hbm> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.gate_proj,
                &patch.gate_proj,
                op,
                p,
            )
        })?;
        path.push("up_proj", |p| {
            <Panels<H, I, Hbm> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.up_proj,
                &patch.up_proj,
                op,
                p,
            )
        })?;
        path.push("down_proj", |p| {
            <mlp::Down<I, H, Hbm> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.down_proj,
                &patch.down_proj,
                op,
                p,
            )
        })
    }
}

impl<H: AxisName, I: AxisName, const N: usize> Transfer for mlp::Mlp<H, I, Layered<N, Hbm>> {
    type In<X: Memory> = mlp::Mlp<H, I, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let gate_proj = path.push("gate_proj", |p| {
            <Panels<H, I, Layered<N, Hbm>> as Transfer>::map::<From, To, Op>(&from.gate_proj, op, p)
        })?;
        let up_proj = path.push("up_proj", |p| {
            <Panels<H, I, Layered<N, Hbm>> as Transfer>::map::<From, To, Op>(&from.up_proj, op, p)
        })?;
        let down_proj = path.push("down_proj", |p| {
            <mlp::Down<I, H, Layered<N, Hbm>> as Transfer>::map::<From, To, Op>(
                &from.down_proj,
                op,
                p,
            )
        })?;
        Ok(mlp::Mlp {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let gate_proj = path.push("gate_proj", |p| {
            <Panels<H, I, Layered<N, Hbm>> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.gate_proj,
                &patch.gate_proj,
                op,
                p,
            )
        })?;
        let up_proj = path.push("up_proj", |p| {
            <Panels<H, I, Layered<N, Hbm>> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.up_proj,
                &patch.up_proj,
                op,
                p,
            )
        })?;
        let down_proj = path.push("down_proj", |p| {
            <mlp::Down<I, H, Layered<N, Hbm>> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.down_proj,
                &patch.down_proj,
                op,
                p,
            )
        })?;
        Ok(mlp::Mlp {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("gate_proj", |p| {
            <Panels<H, I, Layered<N, Hbm>> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.gate_proj,
                &patch.gate_proj,
                op,
                p,
            )
        })?;
        path.push("up_proj", |p| {
            <Panels<H, I, Layered<N, Hbm>> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.up_proj,
                &patch.up_proj,
                op,
                p,
            )
        })?;
        path.push("down_proj", |p| {
            <mlp::Down<I, H, Layered<N, Hbm>> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.down_proj,
                &patch.down_proj,
                op,
                p,
            )
        })
    }
}

// swiglu projections

trait LoadProjections<const N: usize>: Sized {
    fn load_projections(
        loader: &mut Loader<'_>,
        names: [&'static str; N],
    ) -> Result<Self, LoadError>;
}

trait ProjectionWeight<In: AxisName, Out: AxisName, Chips: M + 'static, const N: usize>: Sized {
    fn load_weight(loader: &mut Loader<'_>, names: [&'static str; N]) -> Result<Self, LoadError>;
}

fn joined_bf16<In: AxisName, Out: AxisName, Chips: M + 'static, const N: usize>(
    loader: &mut Loader<'_>,
    names: [&'static str; N],
) -> Result<HostReader<bf16, m![{ Chips }, { m![Out, In] }]>, LoadError> {
    let mut children = Children::default();
    let parts = names
        .iter()
        .map(|name| {
            let item = loader.field(name, name, |l| {
                l.field("weight", "weight", |l| {
                    type Rows<Out, const N: usize> = Symbol<Part<Out, N>>;
                    l.source().host::<
                        bf16,
                        m![{ Rows<Out, N> }, In],
                        m![{ Chips }, { Rows<Out, N> }, In],
                    >(l)
                })
            });
            children.ask(item)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let parts = children.node(parts.into_iter().collect::<Option<Vec<_>>>())?;
    let parts: Vec<Vec<bf16>> = parts.into_iter().map(HostTensor::into_vec).collect();
    let share = Part::<Out, N>::SIZE * In::SIZE;
    let rows: Vec<bf16> = (0..Chips::SIZE)
        .flat_map(|chip| parts.iter().map(move |part| &part[chip * share..][..share]))
        .flatten()
        .copied()
        .collect();
    Ok(ready_vec(rows))
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, S: M + 'static, const N: usize>
    ProjectionWeight<In, Out, Chips, N> for Source<bf16, Chips, S>
{
    fn load_weight(loader: &mut Loader<'_>, names: [&'static str; N]) -> Result<Self, LoadError> {
        Self::from_builder(loader, |l| joined_bf16::<In, Out, Chips, N>(l, names))
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, S: M + 'static, const N: usize>
    ProjectionWeight<In, Out, Chips, N> for Option<Source<bf16, Chips, S>>
{
    fn load_weight(loader: &mut Loader<'_>, names: [&'static str; N]) -> Result<Self, LoadError> {
        Self::from_builder(loader, |l| joined_bf16::<In, Out, Chips, N>(l, names))
    }
}

impl<
    In: AxisName,
    Out: AxisName,
    Chips: M + 'static,
    S: M + 'static,
    const L: usize,
    const N: usize,
> ProjectionWeight<In, Out, Chips, N> for [Source<bf16, Chips, S>; L]
{
    fn load_weight(loader: &mut Loader<'_>, names: [&'static str; N]) -> Result<Self, LoadError> {
        Self::from_builder(loader, |l| joined_bf16::<In, Out, Chips, N>(l, names))
    }
}

impl<
    In: AxisName,
    Out: AxisName,
    Chips: M + 'static,
    S: M + 'static,
    const L: usize,
    const N: usize,
> ProjectionWeight<In, Out, Chips, N> for [Option<Source<bf16, Chips, S>>; L]
{
    fn load_weight(loader: &mut Loader<'_>, names: [&'static str; N]) -> Result<Self, LoadError> {
        Self::from_builder(loader, |l| joined_bf16::<In, Out, Chips, N>(l, names))
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, S: M, T, const N: usize>
    ProjectionWeight<In, Out, Chips, N> for Weight<S, Chips, T>
where
    T: ProjectionWeight<In, Out, Chips, N>,
{
    fn load_weight(loader: &mut Loader<'_>, names: [&'static str; N]) -> Result<Self, LoadError> {
        T::load_weight(loader, names).map(Self::new)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, W, T, const N: usize>
    ProjectionWeight<In, Out, Chips, N>
    for BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>
where
    (W, T):
        PairTarget<f8e4m3, m![{ Chips }, { m![Out, In] }], f32, m![{ Chips }, { m![Out, 1 # 8] }]>,
{
    fn load_weight(loader: &mut Loader<'_>, names: [&'static str; N]) -> Result<Self, LoadError> {
        form::load_joined_block_scaled::<In, Out, Chips, W, T, N>(loader, names)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, T, const N: usize> LoadProjections<N>
    for Linear<In, Out, Chips, T>
where
    T: ProjectionWeight<In, Out, Chips, N>,
{
    fn load_projections(
        loader: &mut Loader<'_>,
        names: [&'static str; N],
    ) -> Result<Self, LoadError> {
        T::load_weight(loader, names).map(|weight| Self {
            affine: Affine::new(weight, ()),
            shape: PhantomData,
        })
    }
}

// swiglu::Mlp

impl<H: AxisName, I: AxisName, F: Footprint, D: Footprint> Footprint for swiglu::Mlp<H, I, F, D>
where
    swiglu::Down<I>: AxisName,
{
    const SIZE: usize = F::SIZE + D::SIZE;
}

impl<H: AxisName, I: AxisName, F, D> Load for swiglu::Mlp<H, I, F, D>
where
    swiglu::Down<I>: AxisName,
    F: LoadProjections<2>,
    D: LoadProjections<1>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let gate_up = children.ask(l.field("gate_up", "", |l| {
                F::load_projections(l, ["gate_proj", "up_proj"])
            }))?;
            let down =
                children.ask(l.field("down", "", |l| D::load_projections(l, ["down_proj"])))?;
            let (gate_up, down) = children.node(gate_up.zip(down))?;
            Ok(Self::new(gate_up, down))
        })
    }
}

impl<H: AxisName, I: AxisName, F: Transfer, D: Transfer> Transfer for swiglu::Mlp<H, I, F, D>
where
    swiglu::Down<I>: AxisName,
{
    type In<X: Memory> = swiglu::Mlp<H, I, F::In<X>, D::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let gate_up = path.push("gate_up", |p| F::map::<From, To, O>(&from.gate_up, op, p))?;
        let down = path.push("down", |p| D::map::<From, To, O>(&from.down, op, p))?;
        Ok(swiglu::Mlp::new(gate_up, down))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let gate_up = path.push("gate_up", |p| {
            F::zip::<Base, Patch, Out, O>(&base.gate_up, &patch.gate_up, op, p)
        })?;
        let down = path.push("down", |p| {
            D::zip::<Base, Patch, Out, O>(&base.down, &patch.down, op, p)
        })?;
        Ok(swiglu::Mlp::new(gate_up, down))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("gate_up", |p| {
            F::overwrite::<Target, Patch, O>(&mut target.gate_up, &patch.gate_up, op, p)
        })?;
        path.push("down", |p| {
            D::overwrite::<Target, Patch, O>(&mut target.down, &patch.down, op, p)
        })
    }
}

// swiglu::spans::fp8::GateUpWeights

impl<H: AxisName, I: AxisName, X: Memory> Footprint for spans::fp8::GateUpWeights<H, I, X>
where
    X::Tensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>>: Footprint,
    X::Tensor<f32, Chip, m![spans::Term, I]>: Footprint,
{
    const SIZE: usize = <X::Tensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>> as Footprint>::SIZE
        + <X::Tensor<f32, Chip, m![spans::Term, I]> as Footprint>::SIZE;
}

impl<H: AxisName, I: AxisName, X: Memory> LoadProjections<2> for spans::fp8::GateUpWeights<H, I, X>
where
    (
        X::Tensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>>,
        X::Tensor<f32, Chip, m![spans::Term, I]>,
    ): PairTarget<
            f8e4m3,
            m![{ Chip }, { m![spans::Term, I, H] }],
            f32,
            m![{ Chip }, { m![spans::Term, I] }],
        >,
{
    fn load_projections(
        loader: &mut Loader<'_>,
        names: [&'static str; 2],
    ) -> Result<Self, LoadError> {
        let (codes, scales) = <(
            X::Tensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>>,
            X::Tensor<f32, Chip, m![spans::Term, I]>,
        )>::from_pair(loader, |l| {
            let mut children = Children::default();
            let gate = children.ask(l.field(names[0], names[0], |l| {
                l.field("weight", "weight", fp8_folded::<m![H], m![I]>)
            }))?;
            let up = children.ask(l.field(names[1], names[1], |l| {
                l.field("weight", "weight", fp8_folded::<m![H], m![I]>)
            }))?;
            let ((gate, gates), (up, ups)) = children.node(gate.zip(up))?;
            Ok((
                ready_vec([gate, up].concat().repeat(Chip::SIZE)),
                ready_vec([gates, ups].concat().repeat(Chip::SIZE)),
            ))
        })?;
        Ok(Self(codes, scales))
    }
}

impl<H: AxisName, I: AxisName> Transfer for spans::fp8::GateUpWeights<H, I, Hbm> {
    type In<X: Memory> = spans::fp8::GateUpWeights<H, I, X>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let codes = path.push("0", |p| {
            <HbmTensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>> as Transfer>::map::<From, To, Op>(
                &from.0, op, p,
            )
        })?;
        let scales = path.push("1", |p| {
            <HbmTensor<f32, Chip, m![spans::Term, I]> as Transfer>::map::<From, To, Op>(
                &from.1, op, p,
            )
        })?;
        Ok(spans::fp8::GateUpWeights(codes, scales))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let codes = path.push("0", |p| {
            <HbmTensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.0, &patch.0, op, p)
        })?;
        let scales = path.push("1", |p| {
            <HbmTensor<f32, Chip, m![spans::Term, I]> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.1, &patch.1, op, p,
            )
        })?;
        Ok(spans::fp8::GateUpWeights(codes, scales))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            <HbmTensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            <HbmTensor<f32, Chip, m![spans::Term, I]> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.1,
                &patch.1,
                op,
                p,
            )
        })
    }
}

impl<H: AxisName, I: AxisName, const N: usize> Transfer
    for spans::fp8::GateUpWeights<H, I, Layered<N, Hbm>>
{
    type In<X: Memory> = spans::fp8::GateUpWeights<H, I, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let codes = path.push("0", |p| {
            <StackedTensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>, N> as Transfer>::map::<
                From,
                To,
                Op,
            >(&from.0, op, p)
        })?;
        let scales = path.push("1", |p| {
            <StackedTensor<f32, Chip, m![spans::Term, I], N> as Transfer>::map::<From, To, Op>(
                &from.1, op, p,
            )
        })?;
        Ok(spans::fp8::GateUpWeights(codes, scales))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let codes = path.push("0", |p| {
            <StackedTensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>, N> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.0, &patch.0, op, p)
        })?;
        let scales =
            path.push("1", |p| {
                <StackedTensor<f32, Chip, m![spans::Term, I], N> as Transfer>::zip::<
                    Base,
                    Patch,
                    Out,
                    Op,
                >(&base.1, &patch.1, op, p)
            })?;
        Ok(spans::fp8::GateUpWeights(codes, scales))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            <StackedTensor<f8e4m3, Chip, spans::fp8::Blocked<H, I>, N> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            <StackedTensor<f32, Chip, m![spans::Term, I], N> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.1, &patch.1, op, p)
        })
    }
}

// swiglu::spans::fp8::DownWeights

impl<H: AxisName, I: AxisName, X: Memory> Footprint for spans::fp8::DownWeights<H, I, X>
where
    X::Tensor<f8e4m3, Chip, spans::fp8::Stored<H, I>>: Footprint,
    X::Tensor<f32, Chip, m![H]>: Footprint,
{
    const SIZE: usize = <X::Tensor<f8e4m3, Chip, spans::fp8::Stored<H, I>> as Footprint>::SIZE
        + <X::Tensor<f32, Chip, m![H]> as Footprint>::SIZE;
}

impl<H: AxisName, I: AxisName, X: Memory> LoadProjections<1> for spans::fp8::DownWeights<H, I, X>
where
    (
        X::Tensor<f8e4m3, Chip, spans::fp8::Stored<H, I>>,
        X::Tensor<f32, Chip, m![H]>,
    ): PairTarget<f8e4m3, m![{ Chip }, { m![H, I] }], f32, m![{ Chip }, { m![H] }]>,
{
    fn load_projections(
        loader: &mut Loader<'_>,
        [name]: [&'static str; 1],
    ) -> Result<Self, LoadError> {
        let (codes, scales) = <(
            X::Tensor<f8e4m3, Chip, spans::fp8::Stored<H, I>>,
            X::Tensor<f32, Chip, m![H]>,
        )>::from_pair(loader, |l| {
            let (codes, scales) = l.field(name, name, |l| {
                l.field("weight", "weight", fp8_folded::<m![I], m![H]>)
            })?;
            Ok((
                ready_vec(codes.repeat(Chip::SIZE)),
                ready_vec(scales.repeat(Chip::SIZE)),
            ))
        })?;
        Ok(Self(codes, scales))
    }
}

impl<H: AxisName, I: AxisName> Transfer for spans::fp8::DownWeights<H, I, Hbm> {
    type In<X: Memory> = spans::fp8::DownWeights<H, I, X>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let codes = path.push("0", |p| {
            <HbmTensor<f8e4m3, Chip, spans::fp8::Stored<H, I>> as Transfer>::map::<From, To, Op>(
                &from.0, op, p,
            )
        })?;
        let scales = path.push("1", |p| {
            <HbmTensor<f32, Chip, m![H]> as Transfer>::map::<From, To, Op>(&from.1, op, p)
        })?;
        Ok(spans::fp8::DownWeights(codes, scales))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let codes = path.push("0", |p| {
            <HbmTensor<f8e4m3, Chip, spans::fp8::Stored<H, I>> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.0, &patch.0, op, p)
        })?;
        let scales = path.push("1", |p| {
            <HbmTensor<f32, Chip, m![H]> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.1, &patch.1, op, p,
            )
        })?;
        Ok(spans::fp8::DownWeights(codes, scales))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            <HbmTensor<f8e4m3, Chip, spans::fp8::Stored<H, I>> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            <HbmTensor<f32, Chip, m![H]> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.1,
                &patch.1,
                op,
                p,
            )
        })
    }
}

impl<H: AxisName, I: AxisName, const N: usize> Transfer
    for spans::fp8::DownWeights<H, I, Layered<N, Hbm>>
{
    type In<X: Memory> = spans::fp8::DownWeights<H, I, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, Op: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let codes = path.push("0", |p| {
            <StackedTensor<f8e4m3, Chip, spans::fp8::Stored<H, I>, N> as Transfer>::map::<
                From,
                To,
                Op,
            >(&from.0, op, p)
        })?;
        let scales = path.push("1", |p| {
            <StackedTensor<f32, Chip, m![H], N> as Transfer>::map::<From, To, Op>(&from.1, op, p)
        })?;
        Ok(spans::fp8::DownWeights(codes, scales))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, Op: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let codes = path.push("0", |p| {
            <StackedTensor<f8e4m3, Chip, spans::fp8::Stored<H, I>, N> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                Op,
            >(&base.0, &patch.0, op, p)
        })?;
        let scales = path.push("1", |p| {
            <StackedTensor<f32, Chip, m![H], N> as Transfer>::zip::<Base, Patch, Out, Op>(
                &base.1, &patch.1, op, p,
            )
        })?;
        Ok(spans::fp8::DownWeights(codes, scales))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, Op: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut Op,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            <StackedTensor<f8e4m3, Chip, spans::fp8::Stored<H, I>, N> as Transfer>::overwrite::<
                Target,
                Patch,
                Op,
            >(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            <StackedTensor<f32, Chip, m![H], N> as Transfer>::overwrite::<Target, Patch, Op>(
                &mut target.1,
                &patch.1,
                op,
                p,
            )
        })
    }
}

// swiglu::spans::fp8::channel

fn packed_down<H: AxisName, I: AxisName, const B: usize, const N: usize>(
    codes: &[f8e4m3],
    offset: usize,
) -> Vec<f8e4m3> {
    const {
        assert!(I::SIZE == 64 * 224 && H::SIZE.is_multiple_of(8));
    }
    let mut packed = Vec::with_capacity(N * 64 * H::SIZE * B);
    for panel in 0..N {
        for cluster in 0..2 {
            for output_owner in 0..8 {
                for input_owner in 0..32 {
                    for output in 0..H::SIZE / 8 {
                        let row = output_owner * (H::SIZE / 8) + output;
                        let input = (cluster * 32 + input_owner) * 224 + offset + panel * B;
                        packed.extend_from_slice(
                            &codes[row * I::SIZE + input..row * I::SIZE + input + B],
                        );
                    }
                }
            }
        }
    }
    packed.repeat(Chip::SIZE)
}

impl<H: AxisName, I: AxisName, W, S> LoadProjections<2>
    for fp8::Rows<m![H], m![spans::Term, I], W, S, fp8::Channel>
where
    (W, S): PairTarget<
            f8e4m3,
            m![{ Chip }, { m![spans::Term, I, H] }],
            bf16,
            m![{ Chip }, { m![spans::Term, I] }],
        >,
{
    fn load_projections(
        loader: &mut Loader<'_>,
        names: [&'static str; 2],
    ) -> Result<Self, LoadError> {
        let (codes, scales) = <(W, S)>::from_pair(loader, |l| {
            let mut children = Children::default();
            let gate = children.ask(l.field(names[0], names[0], |l| {
                l.field("weight", "weight", fp8_channels_bf16::<m![H], m![I]>)
            }))?;
            let up = children.ask(l.field(names[1], names[1], |l| {
                l.field("weight", "weight", fp8_channels_bf16::<m![H], m![I]>)
            }))?;
            let ((gate, gates), (up, ups)) = children.node(gate.zip(up))?;
            Ok((
                ready_vec([gate, up].concat().repeat(Chip::SIZE)),
                ready_vec([gates, ups].concat().repeat(Chip::SIZE)),
            ))
        })?;
        Ok(Self::new(codes, scales))
    }
}

impl<H: AxisName, I: AxisName, W0, W1, S> LoadProjections<1>
    for fp8::Rows<m![I], m![H], (W0, W1), S, fp8::Channel>
where
    (W0, W1, S): TripleTarget<
            f8e4m3,
            m![{ Chip }, { spans::fp8::channel::Stored<H, 64, 3> }],
            f8e4m3,
            m![{ Chip }, { spans::fp8::channel::Stored<H, 32, 1> }],
            bf16,
            m![{ Chip }, H],
        >,
{
    fn load_projections(
        loader: &mut Loader<'_>,
        [name]: [&'static str; 1],
    ) -> Result<Self, LoadError> {
        let (full, tail, scales) = <(W0, W1, S)>::from_triple(loader, |l| {
            let (codes, scales) = l.field(name, name, |l| {
                l.field("weight", "weight", fp8_channels_bf16::<m![I], m![H]>)
            })?;
            Ok((
                ready_vec(packed_down::<H, I, 64, 3>(&codes, 0)),
                ready_vec(packed_down::<H, I, 32, 1>(&codes, 192)),
                ready_vec(scales.repeat(Chip::SIZE)),
            ))
        })?;
        Ok(Self::new((full, tail), scales))
    }
}
