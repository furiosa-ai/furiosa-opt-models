//! [`Load`] and [`Tree`] implementations for weight forms (`Weight`,
//! `BlockScaled`, `fp8`, `nvfp4`, `grouped`, `rounded`, and `sharded`).

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::models::decoder::attention::{Head, KvHeads, llama, qwen3};
use furiosa_opt_kernels::tensor::form::fp8::{self, GROUP};
use furiosa_opt_kernels::tensor::form::grouped::{self, Chunk, Grouped};
use furiosa_opt_kernels::tensor::form::nvfp4::{self, Early, Held, Late, Summed, W4A4, W4A16};
use furiosa_opt_kernels::tensor::form::rounded::Bf16Rounded;
use furiosa_opt_kernels::tensor::form::sharded::Sharded;
use furiosa_opt_kernels::tensor::form::{BlockScaled, Part, Weight};
use furiosa_opt_kernels::tensor::memory::{Hbm, Layered, Memory, StackedTensor};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_kernels::tensor::scaled::{Fp8Channel, ScaleFormat, Scaled};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;

use super::{HostReader, HostTarget, PairTarget, TripleTarget, ready_bytes, ready_vec};
use crate::checkpoint::quantization::{
    Finite, fp8_channels, fp8_channels_bf16, fp8_folded, fp8_grid, fp8_rows, nvfp4_codes,
    nvfp4_factor, nvfp4_scales,
};
use crate::checkpoint::{
    Checkpoint, Children, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Tree, ZipOp,
};
use crate::tensor::Source;

const GROUPED_OUTPUT_BLOCK: usize = 32;
const FP8_SCALE_SPELLINGS: [&str; 2] = ["weight_scale", "weight_scale_inv"];

// Weight

impl<S: M, Chips: M, T: Load> Load for Weight<S, Chips, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("tensor", "", T::load).map(Self::new))
    }
}

impl<S: M, Chips: M, T: Tree> Tree for Weight<S, Chips, T> {
    type In<X: Memory> = Weight<S, Chips, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("tensor", |p| T::map::<From, To, O>(&from.tensor, op, p))
            .map(Weight::new)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("tensor", |p| {
            T::zip::<Base, Patch, Out, O>(&base.tensor, &patch.tensor, op, p)
        })
        .map(Weight::new)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("tensor", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.tensor, &patch.tensor, op, p)
        })
    }
}

// Scaled

impl<C: Tree, S: Tree, F: ScaleFormat> Tree for Scaled<C, S, F> {
    type In<X: Memory> = Scaled<C::In<X>, S::In<X>, F>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let codes = path.push("codes", |p| C::map::<From, To, O>(&from.codes, op, p))?;
        let scales = path.push("scales", |p| S::map::<From, To, O>(&from.scales, op, p))?;
        Ok(Scaled::new(codes, scales))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Dst: Memory, O: ZipOp<'a, Base, Patch, Dst>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Dst>, LoadError> {
        let codes = path.push("codes", |p| {
            C::zip::<Base, Patch, Dst, O>(&base.codes, &patch.codes, op, p)
        })?;
        let scales = path.push("scales", |p| {
            S::zip::<Base, Patch, Dst, O>(&base.scales, &patch.scales, op, p)
        })?;
        Ok(Scaled::new(codes, scales))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("codes", |p| {
            C::overwrite::<Target, Patch, O>(&mut target.codes, &patch.codes, op, p)
        })?;
        path.push("scales", |p| {
            S::overwrite::<Target, Patch, O>(&mut target.scales, &patch.scales, op, p)
        })
    }
}

trait CodeLayout {
    type Codes: M + 'static;
}

impl<E: M + 'static> CodeLayout for Source<f8e4m3, Chip, E> {
    type Codes = E;
}

impl<E: M + 'static> CodeLayout for Option<Source<f8e4m3, Chip, E>> {
    type Codes = E;
}

impl<E: M + 'static, const N: usize> CodeLayout for [Source<f8e4m3, Chip, E>; N] {
    type Codes = E;
}

impl<E: M + 'static, const N: usize> CodeLayout for [Option<Source<f8e4m3, Chip, E>>; N] {
    type Codes = E;
}

trait Fp8ChannelShape {
    type In: M + 'static;
    type Out: M + 'static;
}

impl Fp8ChannelShape for qwen3::fp8::QCodes {
    type In = m![{ Symbol<qwen3::fp8::Hidden> }];
    type Out = m![KvHeads, { Symbol<qwen3::fp8::Groups> }, Head];
}

impl Fp8ChannelShape for qwen3::fp8::KvCodes {
    type In = m![{ Symbol<qwen3::fp8::Hidden> }];
    type Out = m![KvHeads, Head];
}

impl Fp8ChannelShape for qwen3::fp8::OCodes {
    type In = m![{ Symbol<qwen3::fp8::QWidth> }];
    type Out = m![{ Symbol<qwen3::fp8::Hidden> }];
}

impl Fp8ChannelShape for qwen3::fp8::MlpCodes {
    type In = m![{ Symbol<qwen3::fp8::Hidden> }];
    type Out = m![{ Symbol<qwen3::fp8::Intermediate> }];
}

impl Fp8ChannelShape for qwen3::fp8::DownCodes {
    type In = m![{ Symbol<qwen3::fp8::Intermediate> }];
    type Out = m![{ Symbol<qwen3::fp8::Hidden> }];
}

impl Fp8ChannelShape for llama::fp8::MlpCodes {
    type In = m![{ Symbol<llama::fp8::Hidden> }];
    type Out = m![{ Symbol<llama::fp8::Intermediate> }];
}

impl Fp8ChannelShape for llama::fp8::DownCodes {
    type In = m![{ Symbol<llama::fp8::Intermediate> }];
    type Out = m![{ Symbol<llama::fp8::Hidden> }];
}

/// A row's own scale loads as stored; a grid of block scales folds into one a row.
impl<W, T> Load for Scaled<W, T, Fp8Channel>
where
    W: CodeLayout,
    W::Codes: Fp8ChannelShape,
    (W, T): PairTarget<
            f8e4m3,
            m![{ Chip }, { <W::Codes as Fp8ChannelShape>::Out }, {
                <W::Codes as Fp8ChannelShape>::In
            }],
            f32,
            m![{ Chip }, { <W::Codes as Fp8ChannelShape>::Out }],
        >,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let (codes, scales) = <(W, T)>::from_pair(loader, |l| {
            let (codes, scales) = l.field(
                "weight",
                "weight",
                fp8_rows::<<W::Codes as Fp8ChannelShape>::In, <W::Codes as Fp8ChannelShape>::Out>,
            )?;
            Ok((
                ready_vec(codes.repeat(Chip::SIZE)),
                ready_vec(scales.repeat(Chip::SIZE)),
            ))
        })?;
        Ok(Scaled::new(codes, scales))
    }
}

// BlockScaled

impl<In: AxisName, Out: AxisName, E: Scalar, S: Scalar, B: M, C: Tree, Chips: M, W: Tree, T: Tree>
    Tree for BlockScaled<In, Out, E, S, B, C, Chips, W, T>
{
    type In<X: Memory> = BlockScaled<In, Out, E, S, B, C::In<X>, Chips, W::In<X>, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| W::map::<From, To, O>(&from.weight, op, p))?;
        let weight_scale = path.push("weight_scale", |p| {
            T::map::<From, To, O>(&from.weight_scale, op, p)
        })?;
        let contract = path.push("contract", |p| C::map::<From, To, O>(&from.contract, op, p))?;
        Ok(BlockScaled {
            weight,
            weight_scale,
            contract,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Dst: Memory, O: ZipOp<'a, Base, Patch, Dst>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Dst>, LoadError> {
        let weight = path.push("weight", |p| {
            W::zip::<Base, Patch, Dst, O>(&base.weight, &patch.weight, op, p)
        })?;
        let weight_scale = path.push("weight_scale", |p| {
            T::zip::<Base, Patch, Dst, O>(&base.weight_scale, &patch.weight_scale, op, p)
        })?;
        let contract = path.push("contract", |p| {
            C::zip::<Base, Patch, Dst, O>(&base.contract, &patch.contract, op, p)
        })?;
        Ok(BlockScaled {
            weight,
            weight_scale,
            contract,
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
            W::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("weight_scale", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.weight_scale, &patch.weight_scale, op, p)
        })?;
        path.push("contract", |p| {
            C::overwrite::<Target, Patch, O>(&mut target.contract, &patch.contract, op, p)
        })
    }
}

/// How an unquantized BF16 weight is read for online FP8 quantization of leaf `W`.
pub(super) trait UnquantizedSource<In: AxisName, Out: AxisName, Chips: M + 'static>:
    Sized
{
    fn read_finite(loader: &mut Loader<'_>) -> Result<Finite, LoadError>;
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, S: M + 'static>
    UnquantizedSource<In, Out, Chips> for Source<f8e4m3, Chips, S>
{
    fn read_finite(loader: &mut Loader<'_>) -> Result<Finite, LoadError> {
        loader.source().unquantized::<In, Out>(loader)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, S: M + 'static>
    UnquantizedSource<In, Out, Chips> for Option<Source<f8e4m3, Chips, S>>
{
    fn read_finite(loader: &mut Loader<'_>) -> Result<Finite, LoadError> {
        loader.source().unquantized::<In, Out>(loader)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, S: M + 'static, const N: usize>
    UnquantizedSource<In, Out, Chips> for [Source<f8e4m3, Chips, S>; N]
{
    fn read_finite(loader: &mut Loader<'_>) -> Result<Finite, LoadError> {
        loader.source().unquantized::<In, Out>(loader)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, S: M + 'static, const N: usize>
    UnquantizedSource<In, Out, Chips> for [Option<Source<f8e4m3, Chips, S>>; N]
{
    fn read_finite(loader: &mut Loader<'_>) -> Result<Finite, LoadError> {
        loader.source().unquantized::<In, Out>(loader)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, W, T> Load
    for BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>
where
    W: Load + UnquantizedSource<In, Out, Chips>,
    T: Load,
    (W, T):
        PairTarget<f8e4m3, m![{ Chips }, { m![Out, In] }], f32, m![{ Chips }, { m![Out, 1 # 8] }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| match l.source().quantization() {
            None => {
                let mut children = Children::default();
                let weight = children.ask(l.field("weight", "weight", W::load))?;
                let weight_scale =
                    children.ask(l.field("weight_scale", "weight_scale", T::load))?;
                let (weight, weight_scale) = children.node(weight.zip(weight_scale))?;
                Ok(Self {
                    weight,
                    weight_scale,
                    contract: (),
                    shape: PhantomData,
                })
            }
            Some(_) => {
                let (weight, weight_scale) = <(W, T)>::from_pair(l, |l| {
                    let finite = l.field("weight", "weight", W::read_finite)?;
                    let (codes, scales) = l.source().channel_scaled::<In, Out, Chips>(l, finite)?;
                    Ok((
                        ready_vec::<f8e4m3, m![{ Chips }, { m![Out, In] }]>(codes.into_vec()),
                        ready_vec::<f32, m![{ Chips }, { m![Out, 1 # 8] }]>(scales.into_vec()),
                    ))
                })?;
                Ok(Self {
                    weight,
                    weight_scale,
                    contract: (),
                    shape: PhantomData,
                })
            }
        })
    }
}

/// Joins `N` checkpoint projections in output-row order into one channel-scaled FP8 `BlockScaled`.
pub(super) fn load_joined_block_scaled<
    In: AxisName,
    Out: AxisName,
    Chips: M + 'static,
    W,
    T,
    const N: usize,
>(
    loader: &mut Loader<'_>,
    names: [&'static str; N],
) -> Result<BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>, LoadError>
where
    (W, T):
        PairTarget<f8e4m3, m![{ Chips }, { m![Out, In] }], f32, m![{ Chips }, { m![Out, 1 # 8] }]>,
{
    fn joined<D: Copy>(parts: &[Vec<D>], chips: usize, share: usize) -> Vec<D> {
        (0..chips)
            .flat_map(|chip| parts.iter().map(move |part| &part[chip * share..][..share]))
            .flatten()
            .copied()
            .collect()
    }

    let (weight, weight_scale) = <(W, T)>::from_pair(loader, |l| {
        let mut children = Children::default();
        let parts = names
            .iter()
            .map(|name| {
                let item = l.field(name, name, |l| match l.source().quantization() {
                    None => {
                        let mut pair = Children::default();
                        let codes = pair.ask(l.field("weight", "weight", |l| {
                            l.source().host::<
                                f8e4m3,
                                m![{ Symbol<Part<Out, N>> }, In],
                                m![{ Chips }, { m![{ Symbol<Part<Out, N>> }, In] }],
                            >(l)
                        }))?;
                        let scales = pair.ask(l.field("weight_scale", "weight_scale", |l| {
                            l.source().host::<
                                f32,
                                m![{ Symbol<Part<Out, N>> }, 1 # 8],
                                m![{ Chips }, { m![{ Symbol<Part<Out, N>> }, 1 # 8] }],
                            >(l)
                        }))?;
                        pair.node(codes.zip(scales))
                    }
                    Some(_) => {
                        let weight = l.field("weight", "weight", |l| {
                            l.source().unquantized::<In, Part<Out, N>>(l)
                        })?;
                        l.source()
                            .channel_scaled::<In, Part<Out, N>, Chips>(l, weight)
                    }
                });
                children.ask(item)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let parts = children.node(parts.into_iter().collect::<Option<Vec<_>>>())?;
        let (codes, scales): (Vec<_>, Vec<_>) = parts
            .into_iter()
            .map(|(codes, scales)| (codes.into_vec(), scales.into_vec()))
            .unzip();
        let rows = Part::<Out, N>::SIZE;
        Ok((
            ready_vec::<f8e4m3, m![{ Chips }, { m![Out, In] }]>(joined(
                &codes,
                Chips::SIZE,
                rows * In::SIZE,
            )),
            ready_vec::<f32, m![{ Chips }, { m![Out, 1 # 8] }]>(joined(
                &scales,
                Chips::SIZE,
                rows * 8,
            )),
        ))
    })?;
    Ok(BlockScaled {
        weight,
        weight_scale,
        contract: (),
        shape: PhantomData,
    })
}

fn fp8_block_layout<In: AxisName, Out: AxisName>(grid: &[f32]) -> Vec<f32> {
    let (half, padded) = (In::SIZE / (2 * GROUP), fp8::Blocks::<In>::SIZE);
    (0..Out::SIZE / 4)
        .flat_map(|tile| (0..2 * padded).map(move |at| (tile, at / padded, at % padded)))
        .map(|(tile, side, block)| match block < half {
            true => grid[tile * 4 / GROUP * (2 * half) + side * half + block],
            false => 0.0,
        })
        .collect()
}

fn fp8_block_scales<In: AxisName, Out: AxisName, C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ C }, { fp8::Scales<In, Out> }]>, LoadError> {
    let scope = loader.name();
    let names = FP8_SCALE_SPELLINGS.map(|spelling| match scope.as_str() {
        "" => spelling.to_string(),
        scope => format!("{scope}.{spelling}"),
    });
    let grid = fp8_grid::<m![In], m![Out]>(loader, names)?;
    Ok(ready_vec(
        fp8_block_layout::<In, Out>(&grid).repeat(C::SIZE),
    ))
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, W, T> Load
    for BlockScaled<In, Out, f8e4m3, f32, fp8::Scales<In, Out>, fp8::Block, Chips, W, T>
where
    W: Load,
    T: HostTarget<f32, m![{ Chips }, { fp8::Scales<In, Out> }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", W::load))?;
            let weight_scale = children.ask(l.field("weight_scale", "", |l| {
                T::from_builder(l, fp8_block_scales::<In, Out, Chips>)
            }))?;
            let (weight, weight_scale) = children.node(weight.zip(weight_scale))?;
            Ok(Self {
                weight,
                weight_scale,
                contract: fp8::Block,
                shape: PhantomData,
            })
        })
    }
}

pub(super) fn nvfp4_code_reader<C: M + 'static, In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f4e2m1, m![{ C }, { m![Out, In] }]>, LoadError> {
    let host = nvfp4_codes::<C, In, Out>(loader)?;
    Ok(ready_bytes(loader.name(), host.into_buffer().into()))
}

fn load_nvfp4_block_scaled<In, Out, C, W, T>(
    loader: &mut Loader<'_>,
    codes_name: &str,
) -> Result<BlockScaled<In, Out, f4e2m1, f8e4m3, nvfp4::Scales<In, Out>, C, Chip, W, T>, LoadError>
where
    In: AxisName,
    Out: AxisName,
    W: HostTarget<f4e2m1, m![{ Chip }, { m![Out, In] }]>,
    T: Load,
    C: Load,
{
    loader.strict(|l| {
        let mut children = Children::default();
        let weight = children.ask(l.field("weight", codes_name, |l| {
            W::from_builder(l, nvfp4_code_reader::<Chip, In, Out>)
        }))?;
        let weight_scale = children.ask(l.field("weight_scale", "weight_scale", T::load))?;
        let contract = children.ask(l.field("contract", "", C::load))?;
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

impl<In: AxisName, Out: AxisName, A, X: Memory, W, T> Load
    for BlockScaled<In, Out, f4e2m1, f8e4m3, nvfp4::Scales<In, Out>, Late<A, X>, Chip, W, T>
where
    W: HostTarget<f4e2m1, m![{ Chip }, { m![Out, In] }]>,
    T: Load,
    Late<A, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        load_nvfp4_block_scaled(loader, "weight")
    }
}

impl<In: AxisName, Out: AxisName, A, X: Memory, W, T> Load
    for BlockScaled<In, Out, f4e2m1, f8e4m3, nvfp4::Scales<In, Out>, Early<A, X>, Chip, W, T>
where
    W: HostTarget<f4e2m1, m![{ Chip }, { m![Out, In] }]>,
    T: Load,
    Early<A, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        load_nvfp4_block_scaled(loader, "weight_packed")
    }
}

impl<In: AxisName, Out: AxisName, A, X: Memory, W, T> Load
    for BlockScaled<In, Out, f4e2m1, f8e4m3, nvfp4::Scales<In, Out>, Summed<A, X>, Chip, W, T>
where
    W: HostTarget<f4e2m1, m![{ Chip }, { m![Out, In] }]>,
    T: Load,
    Summed<A, X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        load_nvfp4_block_scaled(loader, "weight_packed")
    }
}

// fp8

impl Load for fp8::Block {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Tree for fp8::Block {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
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

impl Load for fp8::Cancelled {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Tree for fp8::Cancelled {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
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

impl<In, Out, W: Tree, S: Tree, Format> Tree for fp8::Rows<In, Out, W, S, Format> {
    type In<X: Memory> = fp8::Rows<In, Out, W::In<X>, S::In<X>, Format>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let codes = path.push("0", |p| W::map::<From, To, O>(&from.0, op, p))?;
        let scales = path.push("1", |p| S::map::<From, To, O>(&from.1, op, p))?;
        Ok(fp8::Rows::new(codes, scales))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Dst: Memory, O: ZipOp<'a, Base, Patch, Dst>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Dst>, LoadError> {
        let codes = path.push("0", |p| {
            W::zip::<Base, Patch, Dst, O>(&base.0, &patch.0, op, p)
        })?;
        let scales = path.push("1", |p| {
            S::zip::<Base, Patch, Dst, O>(&base.1, &patch.1, op, p)
        })?;
        Ok(fp8::Rows::new(codes, scales))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            W::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            S::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })
    }
}

trait BlockRowsTarget<In: M + 'static, Out: M + 'static>: Sized {
    fn load_rows(loader: &mut Loader<'_>) -> Result<Self, LoadError>;
}

fn exact_folded_reader<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>, LoadError> {
    let (codes, rows) = fp8_folded::<In, Out>(loader)?;
    let exact = |(index, code): (usize, f8e4m3)| {
        let value = f64::from(code.to_f32()) * f64::from(rows[index / In::SIZE]);
        let folded = f8e4m3::from_f32(value as f32);
        (f64::from(folded.to_f32()) == value).then_some(folded)
    };
    let codes = codes
        .into_iter()
        .enumerate()
        .map(exact)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| LoadError::InvalidData {
            name: loader.name(),
            reason: "a row's block scale does not fold into its E4M3 codes exactly, and the form holds no row scales".into(),
        })?;
    Ok(ready_vec(codes.repeat(Chip::SIZE)))
}

fn cancelled_folded_reader<In: M + 'static, Heads: AxisName, Head: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f8e4m3, m![{ Chip }, { m![{ m![Heads, Head] }, { In }] }]>, LoadError> {
    let (codes, rows) = fp8_folded::<In, m![Heads, Head]>(loader)?;
    let shared = |head: &[f32]| head.iter().all(|&row| row == head[0]);
    if !rows.chunks_exact(Head::SIZE).all(shared) {
        return Err(LoadError::InvalidData {
            name: loader.name(),
            reason: "the rows of a head hold different block scales".into(),
        });
    }
    Ok(ready_vec(codes.repeat(Chip::SIZE)))
}

fn folded_pair_reader<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    ),
    LoadError,
> {
    let (codes, rows) = fp8_folded::<In, Out>(loader)?;
    Ok((
        ready_vec(codes.repeat(Chip::SIZE)),
        ready_vec(rows.repeat(Chip::SIZE)),
    ))
}

impl<In: M + 'static, Out: M + 'static, W> BlockRowsTarget<In, Out> for (W, ())
where
    W: HostTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
{
    fn load_rows(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let codes = W::from_builder(loader, exact_folded_reader::<In, Out>)?;
        Ok((codes, ()))
    }
}

impl<In: M + 'static, Heads: AxisName, Head: AxisName, W> BlockRowsTarget<In, m![Heads, Head]>
    for (W, fp8::Cancelled)
where
    W: HostTarget<f8e4m3, m![{ Chip }, { m![{ m![Heads, Head] }, { In }] }]>,
{
    fn load_rows(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let codes = W::from_builder(loader, cancelled_folded_reader::<In, Heads, Head>)?;
        Ok((codes, fp8::Cancelled))
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> BlockRowsTarget<In, Out>
    for (W, Source<f32, Chip, L>)
where
    (W, Source<f32, Chip, L>):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], f32, m![{ Chip }, { Out }]>,
{
    fn load_rows(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, Source<f32, Chip, L>)>::from_pair(loader, folded_pair_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> BlockRowsTarget<In, Out>
    for (W, Option<Source<f32, Chip, L>>)
where
    (W, Option<Source<f32, Chip, L>>):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], f32, m![{ Chip }, { Out }]>,
{
    fn load_rows(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, Option<Source<f32, Chip, L>>)>::from_pair(loader, folded_pair_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize> BlockRowsTarget<In, Out>
    for (W, [Source<f32, Chip, L>; N])
where
    (W, [Source<f32, Chip, L>; N]):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], f32, m![{ Chip }, { Out }]>,
{
    fn load_rows(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, [Source<f32, Chip, L>; N])>::from_pair(loader, folded_pair_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize> BlockRowsTarget<In, Out>
    for (W, [Option<Source<f32, Chip, L>>; N])
where
    (W, [Option<Source<f32, Chip, L>>; N]):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], f32, m![{ Chip }, { Out }]>,
{
    fn load_rows(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, [Option<Source<f32, Chip, L>>; N])>::from_pair(loader, folded_pair_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, S> Load for fp8::Rows<In, Out, W, S, fp8::Block>
where
    (W, S): BlockRowsTarget<In, Out>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let (codes, scales) = <(W, S)>::load_rows(loader)?;
        Ok(Self::new(codes, scales))
    }
}

trait ChannelRowsTarget<In: M + 'static, Out: M + 'static>: Sized {
    fn load_channels(loader: &mut Loader<'_>) -> Result<Self, LoadError>;
}

fn channel_f32_reader<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<f32, m![{ Chip }, { Out }]>,
    ),
    LoadError,
> {
    let (codes, rows) = fp8_channels::<In, Out>(loader)?;
    Ok((
        ready_vec(codes.repeat(Chip::SIZE)),
        ready_vec(rows.repeat(Chip::SIZE)),
    ))
}

fn channel_bf16_reader<In: M + 'static, Out: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>,
        HostReader<bf16, m![{ Chip }, { Out }]>,
    ),
    LoadError,
> {
    let (codes, rows) = fp8_channels_bf16::<In, Out>(loader)?;
    Ok((
        ready_vec(codes.repeat(Chip::SIZE)),
        ready_vec(rows.repeat(Chip::SIZE)),
    ))
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> ChannelRowsTarget<In, Out>
    for (W, Source<f32, Chip, L>)
where
    (W, Source<f32, Chip, L>):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], f32, m![{ Chip }, { Out }]>,
{
    fn load_channels(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, Source<f32, Chip, L>)>::from_pair(loader, channel_f32_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> ChannelRowsTarget<In, Out>
    for (W, Option<Source<f32, Chip, L>>)
where
    (W, Option<Source<f32, Chip, L>>):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], f32, m![{ Chip }, { Out }]>,
{
    fn load_channels(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, Option<Source<f32, Chip, L>>)>::from_pair(loader, channel_f32_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize>
    ChannelRowsTarget<In, Out> for (W, [Source<f32, Chip, L>; N])
where
    (W, [Source<f32, Chip, L>; N]):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], f32, m![{ Chip }, { Out }]>,
{
    fn load_channels(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, [Source<f32, Chip, L>; N])>::from_pair(loader, channel_f32_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize>
    ChannelRowsTarget<In, Out> for (W, [Option<Source<f32, Chip, L>>; N])
where
    (W, [Option<Source<f32, Chip, L>>; N]):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], f32, m![{ Chip }, { Out }]>,
{
    fn load_channels(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, [Option<Source<f32, Chip, L>>; N])>::from_pair(loader, channel_f32_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> ChannelRowsTarget<In, Out>
    for (W, Source<bf16, Chip, L>)
where
    (W, Source<bf16, Chip, L>):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], bf16, m![{ Chip }, { Out }]>,
{
    fn load_channels(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, Source<bf16, Chip, L>)>::from_pair(loader, channel_bf16_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static> ChannelRowsTarget<In, Out>
    for (W, Option<Source<bf16, Chip, L>>)
where
    (W, Option<Source<bf16, Chip, L>>):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], bf16, m![{ Chip }, { Out }]>,
{
    fn load_channels(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, Option<Source<bf16, Chip, L>>)>::from_pair(loader, channel_bf16_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize>
    ChannelRowsTarget<In, Out> for (W, [Source<bf16, Chip, L>; N])
where
    (W, [Source<bf16, Chip, L>; N]):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], bf16, m![{ Chip }, { Out }]>,
{
    fn load_channels(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, [Source<bf16, Chip, L>; N])>::from_pair(loader, channel_bf16_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, L: M + 'static, const N: usize>
    ChannelRowsTarget<In, Out> for (W, [Option<Source<bf16, Chip, L>>; N])
where
    (W, [Option<Source<bf16, Chip, L>>; N]):
        PairTarget<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }], bf16, m![{ Chip }, { Out }]>,
{
    fn load_channels(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        <(W, [Option<Source<bf16, Chip, L>>; N])>::from_pair(loader, channel_bf16_reader::<In, Out>)
    }
}

impl<In: M + 'static, Out: M + 'static, W, S> Load for fp8::Rows<In, Out, W, S, fp8::Channel>
where
    (W, S): ChannelRowsTarget<In, Out>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let (codes, scales) = <(W, S)>::load_channels(loader)?;
        Ok(Self::new(codes, scales))
    }
}

// nvfp4

impl Load for W4A16 {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.ignore("input_scale");
            l.ignore("input_global_scale");
            Ok(Self)
        })
    }
}

impl Tree for W4A16 {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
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

impl Tree for W4A4<Hbm> {
    type In<X: Memory> = W4A4<X>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let global = path.push("global", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::map::<From, To, O>(&from.global, op, p)
        })?;
        let restore = path.push("restore", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::map::<From, To, O>(&from.restore, op, p)
        })?;
        Ok(W4A4 { global, restore })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let global = path.push("global", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::zip::<Base, Patch, Out, O>(
                &base.global,
                &patch.global,
                op,
                p,
            )
        })?;
        let restore = path.push("restore", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::zip::<Base, Patch, Out, O>(
                &base.restore,
                &patch.restore,
                op,
                p,
            )
        })?;
        Ok(W4A4 { global, restore })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("global", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::overwrite::<Target, Patch, O>(
                &mut target.global,
                &patch.global,
                op,
                p,
            )
        })?;
        path.push("restore", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::overwrite::<Target, Patch, O>(
                &mut target.restore,
                &patch.restore,
                op,
                p,
            )
        })
    }
}

impl<const N: usize> Tree for W4A4<Layered<N, Hbm>> {
    type In<X: Memory> = W4A4<Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let global = path.push("global", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::map::<From, To, O>(
                &from.global,
                op,
                p,
            )
        })?;
        let restore = path.push("restore", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::map::<From, To, O>(
                &from.restore,
                op,
                p,
            )
        })?;
        Ok(W4A4 { global, restore })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let global = path.push("global", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::zip::<Base, Patch, Out, O>(
                &base.global,
                &patch.global,
                op,
                p,
            )
        })?;
        let restore = path.push("restore", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::zip::<Base, Patch, Out, O>(
                &base.restore,
                &patch.restore,
                op,
                p,
            )
        })?;
        Ok(W4A4 { global, restore })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("global", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::overwrite::<Target, Patch, O>(
                &mut target.global,
                &patch.global,
                op,
                p,
            )
        })?;
        path.push("restore", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::overwrite::<Target, Patch, O>(
                &mut target.restore,
                &patch.restore,
                op,
                p,
            )
        })
    }
}

impl<A: Load, X: Memory> Load for Early<A, X>
where
    Held<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let input = children.ask(l.field("input", "", A::load))?;
            let global = children.ask(l.field("global", "weight_global_scale", Held::<X>::load))?;
            children
                .node(input.zip(global))
                .map(|(input, global)| Self { input, global })
        })
    }
}

impl<A: Tree> Tree for Early<A, Hbm> {
    type In<X: Memory> = Early<A::In<X>, X>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let input = path.push("input", |p| A::map::<From, To, O>(&from.input, op, p))?;
        let global = path.push("global", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::map::<From, To, O>(&from.global, op, p)
        })?;
        Ok(Early { input, global })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let input = path.push("input", |p| {
            A::zip::<Base, Patch, Out, O>(&base.input, &patch.input, op, p)
        })?;
        let global = path.push("global", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::zip::<Base, Patch, Out, O>(
                &base.global,
                &patch.global,
                op,
                p,
            )
        })?;
        Ok(Early { input, global })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("input", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.input, &patch.input, op, p)
        })?;
        path.push("global", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::overwrite::<Target, Patch, O>(
                &mut target.global,
                &patch.global,
                op,
                p,
            )
        })
    }
}

impl<A: Tree, const N: usize> Tree for Early<A, Layered<N, Hbm>> {
    type In<X: Memory> = Early<A::In<X>, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let input = path.push("input", |p| A::map::<From, To, O>(&from.input, op, p))?;
        let global = path.push("global", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::map::<From, To, O>(
                &from.global,
                op,
                p,
            )
        })?;
        Ok(Early { input, global })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let input = path.push("input", |p| {
            A::zip::<Base, Patch, Out, O>(&base.input, &patch.input, op, p)
        })?;
        let global = path.push("global", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::zip::<Base, Patch, Out, O>(
                &base.global,
                &patch.global,
                op,
                p,
            )
        })?;
        Ok(Early { input, global })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("input", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.input, &patch.input, op, p)
        })?;
        path.push("global", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::overwrite::<Target, Patch, O>(
                &mut target.global,
                &patch.global,
                op,
                p,
            )
        })
    }
}

impl<A: Load, X: Memory> Load for Summed<A, X>
where
    Held<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let input = children.ask(l.field("input", "", A::load))?;
            let global = children.ask(l.field("global", "weight_global_scale", Held::<X>::load))?;
            children
                .node(input.zip(global))
                .map(|(input, global)| Self { input, global })
        })
    }
}

impl<A: Tree> Tree for Summed<A, Hbm> {
    type In<X: Memory> = Summed<A::In<X>, X>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let input = path.push("input", |p| A::map::<From, To, O>(&from.input, op, p))?;
        let global = path.push("global", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::map::<From, To, O>(&from.global, op, p)
        })?;
        Ok(Summed { input, global })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let input = path.push("input", |p| {
            A::zip::<Base, Patch, Out, O>(&base.input, &patch.input, op, p)
        })?;
        let global = path.push("global", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::zip::<Base, Patch, Out, O>(
                &base.global,
                &patch.global,
                op,
                p,
            )
        })?;
        Ok(Summed { input, global })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("input", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.input, &patch.input, op, p)
        })?;
        path.push("global", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::overwrite::<Target, Patch, O>(
                &mut target.global,
                &patch.global,
                op,
                p,
            )
        })
    }
}

impl<A: Tree, const N: usize> Tree for Summed<A, Layered<N, Hbm>> {
    type In<X: Memory> = Summed<A::In<X>, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let input = path.push("input", |p| A::map::<From, To, O>(&from.input, op, p))?;
        let global = path.push("global", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::map::<From, To, O>(
                &from.global,
                op,
                p,
            )
        })?;
        Ok(Summed { input, global })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let input = path.push("input", |p| {
            A::zip::<Base, Patch, Out, O>(&base.input, &patch.input, op, p)
        })?;
        let global = path.push("global", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::zip::<Base, Patch, Out, O>(
                &base.global,
                &patch.global,
                op,
                p,
            )
        })?;
        Ok(Summed { input, global })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("input", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.input, &patch.input, op, p)
        })?;
        path.push("global", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::overwrite::<Target, Patch, O>(
                &mut target.global,
                &patch.global,
                op,
                p,
            )
        })
    }
}

impl<X: Memory> Load for Late<W4A16, X>
where
    Held<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let input = l.field("input", "", W4A16::load)?;
            let output = l.field("output", "weight_scale_2", Held::<X>::load)?;
            Ok(Self { input, output })
        })
    }
}

fn late_w4a4_reader(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
        HostReader<f32, m![{ Chip }, { m![1 # 8] }]>,
    ),
    LoadError,
> {
    let [input, weight] = nvfp4_scales(loader, ["input_scale", "weight_scale_2"])?;
    let global = 1.0 / input;
    Ok((
        ready_vec(nvfp4_factor::<Chip>(input * weight).into_vec()),
        ready_vec(nvfp4_factor::<Chip>(global).into_vec()),
        ready_vec(nvfp4_factor::<Chip>(1.0 / global).into_vec()),
    ))
}

impl<X: Memory> Load for Late<W4A4<X>, X>
where
    (Held<X>, Held<X>, Held<X>): TripleTarget<
            f32,
            m![{ Chip }, { m![1 # 8] }],
            f32,
            m![{ Chip }, { m![1 # 8] }],
            f32,
            m![{ Chip }, { m![1 # 8] }],
        >,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let (output, global, restore) =
            <(Held<X>, Held<X>, Held<X>)>::from_triple(loader, late_w4a4_reader)?;
        Ok(Self {
            input: W4A4 { global, restore },
            output,
        })
    }
}

impl<A: Tree> Tree for Late<A, Hbm> {
    type In<X: Memory> = Late<A::In<X>, X>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let input = path.push("input", |p| A::map::<From, To, O>(&from.input, op, p))?;
        let output = path.push("output", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::map::<From, To, O>(&from.output, op, p)
        })?;
        Ok(Late { input, output })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let input = path.push("input", |p| {
            A::zip::<Base, Patch, Out, O>(&base.input, &patch.input, op, p)
        })?;
        let output = path.push("output", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::zip::<Base, Patch, Out, O>(
                &base.output,
                &patch.output,
                op,
                p,
            )
        })?;
        Ok(Late { input, output })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("input", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.input, &patch.input, op, p)
        })?;
        path.push("output", |p| {
            <HbmTensor<f32, Chip, m![1 # 8]> as Tree>::overwrite::<Target, Patch, O>(
                &mut target.output,
                &patch.output,
                op,
                p,
            )
        })
    }
}

impl<A: Tree, const N: usize> Tree for Late<A, Layered<N, Hbm>> {
    type In<X: Memory> = Late<A::In<X>, Layered<N, X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let input = path.push("input", |p| A::map::<From, To, O>(&from.input, op, p))?;
        let output = path.push("output", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::map::<From, To, O>(
                &from.output,
                op,
                p,
            )
        })?;
        Ok(Late { input, output })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let input = path.push("input", |p| {
            A::zip::<Base, Patch, Out, O>(&base.input, &patch.input, op, p)
        })?;
        let output = path.push("output", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::zip::<Base, Patch, Out, O>(
                &base.output,
                &patch.output,
                op,
                p,
            )
        })?;
        Ok(Late { input, output })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("input", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.input, &patch.input, op, p)
        })?;
        path.push("output", |p| {
            <StackedTensor<f32, Chip, m![1 # 8], N> as Tree>::overwrite::<Target, Patch, O>(
                &mut target.output,
                &patch.output,
                op,
                p,
            )
        })
    }
}

// grouped

/// Packs a chip-major `[Out, In]` BF16 matrix into K-grouped output blocks, preserving every bit.
pub(super) fn pack_grouped<In: AxisName, Out: AxisName, Chips: M>(
    host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
) -> HostTensor<bf16, m![{ Chips }, { grouped::Layout<In, Out> }]> {
    pack_host::<In, Out, _, _>(host, Chips::SIZE)
}

/// Packs a replicated `[Out, In]` BF16 matrix into K-grouped output blocks.
pub(super) fn pack_replicated<In: AxisName, Out: AxisName>(
    host: HostTensor<bf16, m![Out, In]>,
) -> HostTensor<bf16, grouped::Layout<In, Out>> {
    pack_host::<In, Out, _, _>(host, 1)
}

fn pack_host<In: AxisName, Out: AxisName, S: M, E: M>(
    host: HostTensor<bf16, S>,
    chips: usize,
) -> HostTensor<bf16, E> {
    const {
        assert!(
            Out::SIZE > 0
                && Out::SIZE.is_multiple_of(GROUPED_OUTPUT_BLOCK)
                && Chunk::<In, Out>::SIZE > 0
                && In::SIZE.is_multiple_of(Chunk::<In, Out>::SIZE)
        );
    }
    let src = host.into_buffer();
    let chunk = Chunk::<In, Out>::SIZE;
    let parts = In::SIZE / chunk;
    let blocks = Out::SIZE / GROUPED_OUTPUT_BLOCK;
    let width = size_of::<bf16>();
    let run = chunk * width;
    let row = In::SIZE * width;
    let block_bytes = GROUPED_OUTPUT_BLOCK * row;
    let chip_bytes = Out::SIZE * row;
    assert_eq!(src.len(), chips * chip_bytes);

    let mut dst = vec![0_u8; src.len()];
    dst.par_chunks_exact_mut(block_bytes)
        .enumerate()
        .for_each(|(idx, target)| {
            let chip = idx / blocks;
            let block = idx % blocks;
            let chip_src = &src[chip * chip_bytes..][..chip_bytes];
            for part in 0..parts {
                for r in 0..GROUPED_OUTPUT_BLOCK {
                    let from = (block * GROUPED_OUTPUT_BLOCK + r) * row + part * run;
                    let to = (part * GROUPED_OUTPUT_BLOCK + r) * run;
                    target[to..][..run].copy_from_slice(&chip_src[from..][..run]);
                }
            }
        });
    HostTensor::try_from(HostBuffer::from_vec(dst)).expect("layout preserves byte length")
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, T>
    HostTarget<bf16, m![{ Chips }, { m![Out, In] }]> for Grouped<In, Out, Chips, T>
where
    T: HostTarget<bf16, m![{ Chips }, { grouped::Layout<In, Out> }]>,
{
    fn from_builder(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        )
            -> Result<HostReader<bf16, m![{ Chips }, { m![Out, In] }]>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_builder(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || {
                Ok(pack_grouped::<In, Out, Chips>(reader()?))
            }))
        })
        .map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }

    fn from_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(
            &mut Loader<'_>,
        )
            -> Result<HostReader<bf16, m![{ Chips }, { m![Out, In] }]>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_const(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || {
                Ok(pack_grouped::<In, Out, Chips>(reader()?))
            }))
        })
        .map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, T> HostTarget<bf16, m![Out, In]>
    for Grouped<In, Out, Chips, T>
where
    T: HostTarget<bf16, grouped::Layout<In, Out>>,
{
    fn from_builder(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<bf16, m![Out, In]>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_builder(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || Ok(pack_replicated::<In, Out>(reader()?))))
        })
        .map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }

    fn from_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<bf16, m![Out, In]>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_const(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || Ok(pack_replicated::<In, Out>(reader()?))))
        })
        .map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, T> Load for Grouped<In, Out, Chips, T>
where
    T: HostTarget<bf16, grouped::Layout<In, Out>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            if Checkpoint::splits::<Chips, m![Out, In]>() {
                return Err(LoadError::Unsupported {
                    name: l.name(),
                    reason: "grouped checkpoint load cannot split Out or In across chips".into(),
                });
            }
            let weight = T::from_builder(l, |l| {
                l.compare()?;
                let (name, (dtype, shape)) = l.header()?;
                Checkpoint::admit::<bf16, m![Out, In], grouped::Layout<In, Out>>(
                    dtype, shape, &name,
                )?;
                let stored = l.source().tensor(&name).expect("header found this tensor");
                Ok(Arc::new(move || {
                    let view = stored.view(&name);
                    Checkpoint::value::<bf16, m![Out, In], grouped::Layout<In, Out>>(&view, &name)
                }))
            })?;
            Ok(Self {
                weight,
                shape: PhantomData,
            })
        })
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, T: Tree> Tree for Grouped<In, Out, Chips, T> {
    type In<X: Memory> = Grouped<In, Out, Chips, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| T::map::<From, To, O>(&from.weight, op, p))?;
        Ok(Grouped {
            weight,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Dst: Memory, O: ZipOp<'a, Base, Patch, Dst>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Dst>, LoadError> {
        let weight = path.push("weight", |p| {
            T::zip::<Base, Patch, Dst, O>(&base.weight, &patch.weight, op, p)
        })?;
        Ok(Grouped {
            weight,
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
        })
    }
}

// rounded

/// Projects an FP32 value onto BF16 precision while keeping the FP32 representation.
pub(super) fn round_f32(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

/// Projects every element of `host` onto BF16 precision in FP32 representation.
pub(super) fn round_host<L: M>(host: HostTensor<f32, L>) -> HostTensor<f32, L> {
    HostTensor::from_vec(host.into_vec().into_iter().map(round_f32))
}

impl<C: M + 'static, A: AxisName, E: M + 'static, T> Load for Bf16Rounded<C, m![A], T, E>
where
    T: HostTarget<f32, m![{ C }, { E }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let tensor = T::from_builder(l, |l| {
                let (name, (dtype, shape)) = l.header()?;
                let expected = [A::SIZE];
                if shape != expected {
                    return Err(LoadError::InvalidData {
                        name,
                        reason: format!("shape {shape:?}, the leaf holds {expected:?}"),
                    });
                }
                Checkpoint::admit::<f32, m![A], m![{ C }, { E }]>(dtype, shape, &name)?;
                let stored = l.source().tensor(&name).expect("header found this tensor");
                Ok(Arc::new(move || {
                    let view = stored.view(&name);
                    let host = Checkpoint::value::<f32, m![A], m![{ C }, { E }]>(&view, &name)?;
                    Ok(round_host(host))
                }))
            })?;
            Ok(Self(tensor, PhantomData))
        })
    }
}

impl<C: M, S: M, E: M, T: Tree> Tree for Bf16Rounded<C, S, T, E> {
    type In<X: Memory> = Bf16Rounded<C, S, T::In<X>, E>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let tensor = path.push("0", |p| T::map::<From, To, O>(&from.0, op, p))?;
        Ok(Bf16Rounded(tensor, PhantomData))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let tensor = path.push("0", |p| {
            T::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        Ok(Bf16Rounded(tensor, PhantomData))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

// sharded

impl<In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M + 'static, T> Load
    for Sharded<In, Out, WI, WO, C, T>
where
    T: HostTarget<bf16, m![{ C }, { m![Out, In] }]>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        const {
            assert!(C::SIZE > 0 && In::SIZE > 0 && Out::SIZE > 0);
            assert!(
                (WI::SIZE == In::SIZE && WO::SIZE == Out::SIZE * C::SIZE)
                    || (WO::SIZE == Out::SIZE && WI::SIZE == In::SIZE * C::SIZE)
            );
        }
        loader.strict(|l| {
            let tensor = T::from_builder(l, |l| {
                l.compare()?;
                let (name, (dtype, shape)) = l.header()?;
                if const { WI::SIZE == In::SIZE } {
                    type ByOutput<WO, Out, WI> =
                        m![WO / ({ Symbol<Out> }), WO % ({ Symbol<Out> }), WI];
                    Checkpoint::admit::<bf16, m![WO, WI], ByOutput<WO, Out, WI>>(
                        dtype, shape, &name,
                    )?;
                } else {
                    type ByInput<WI, In, WO> = m![WI / ({ Symbol<In> }), WO, WI % ({ Symbol<In> })];
                    Checkpoint::admit::<bf16, m![WO, WI], ByInput<WI, In, WO>>(
                        dtype, shape, &name,
                    )?;
                }
                let stored = l.source().tensor(&name).expect("header found this tensor");
                Ok(Arc::new(move || {
                    let view = stored.view(&name);
                    let bytes = if const { WI::SIZE == In::SIZE } {
                        type ByOutput<WO, Out, WI> =
                            m![WO / ({ Symbol<Out> }), WO % ({ Symbol<Out> }), WI];
                        Checkpoint::value::<bf16, m![WO, WI], ByOutput<WO, Out, WI>>(&view, &name)?
                            .into_buffer()
                    } else {
                        type ByInput<WI, In, WO> =
                            m![WI / ({ Symbol<In> }), WO, WI % ({ Symbol<In> })];
                        Checkpoint::value::<bf16, m![WO, WI], ByInput<WI, In, WO>>(&view, &name)?
                            .into_buffer()
                    };
                    HostTensor::try_from(bytes).map_err(|error| LoadError::InvalidData {
                        name: name.clone(),
                        reason: error.to_string(),
                    })
                }))
            })?;
            Ok(Self {
                tensor,
                shape: PhantomData,
            })
        })
    }
}

impl<In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M, T: Tree> Tree
    for Sharded<In, Out, WI, WO, C, T>
{
    type In<X: Memory> = Sharded<In, Out, WI, WO, C, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let tensor = path.push("tensor", |p| T::map::<From, To, O>(&from.tensor, op, p))?;
        Ok(Sharded {
            tensor,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Dst: Memory, O: ZipOp<'a, Base, Patch, Dst>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Dst>, LoadError> {
        let tensor = path.push("tensor", |p| {
            T::zip::<Base, Patch, Dst, O>(&base.tensor, &patch.tensor, op, p)
        })?;
        Ok(Sharded {
            tensor,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("tensor", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.tensor, &patch.tensor, op, p)
        })
    }
}
