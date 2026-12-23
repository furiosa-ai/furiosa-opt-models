//! Weight and activation forms: how a tensor's values are stored and the numerical contract that
//! returns them to the values an op computes with.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::quantization::fp8 as online;
use crate::load::{Checkpoint, Children, Context, Load, LoadError};
use crate::tensor::memory::Memory;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;

pub mod fp8;
pub mod grouped;
pub mod nvfp4;
pub mod rounded;
pub mod sharded;
pub mod split;

/// Codes of `E` in [output, input] order with one `S` scale for each block of them, the scales
/// stored in mapping `B`, which returns them to the values a linear multiplies under contract `C`;
/// the codes are held as `W` and the scales as `T`, owned or borrowed.
#[derive(DeviceSend, Load)]
#[load(tree)]
pub struct BlockScaled<
    In: AxisName,
    Out: AxisName,
    E: Scalar,
    S: Scalar,
    B: M,
    C,
    Chips: M = Chip,
    W = HbmTensor<E, Chips, m![Out, In]>,
    T = HbmTensor<S, Chips, B>,
> {
    /// Codes in [output, input] order.
    pub weight: W,
    /// The scale of each block of codes.
    pub weight_scale: T,
    /// The operands of the contract.
    #[load(rename = "")]
    pub contract: C,
    pub shape: PhantomData<fn() -> (In, Out, E, S, B, Chips)>,
}

impl<In: AxisName, Out: AxisName, E: Scalar, S: Scalar, B: M, C, Chips: M, W, T>
    BlockScaled<In, Out, E, S, B, C, Chips, W, T>
{
    pub fn codes(&self) -> &HbmTensor<E, Chips, m![Out, In]>
    where
        W: Borrow<HbmTensor<E, Chips, m![Out, In]>>,
    {
        self.weight.borrow()
    }

    pub fn scales(&self) -> &HbmTensor<S, Chips, B>
    where
        T: Borrow<HbmTensor<S, Chips, B>>,
    {
        self.weight_scale.borrow()
    }
}

/// The checkpoint projections `names` under the context's name, read as one weight whose output
/// rows are theirs in order, as a packed gated MLP holds its gate, then its up projection.
#[derive(Clone, Copy)]
pub struct Projections<'a, const N: usize> {
    pub from: &'a Checkpoint,
    pub names: [&'static str; N],
}

/// The output rows of one of the `N` projections a weight of `Out` rows holds in order.
#[derive(Clone, Debug)]
pub struct Part<Out, const N: usize>(PhantomData<Out>);

impl<Out: AxisName, const N: usize> AxisName for Part<Out, N> {
    const NAME: Ident = Ident::new("Part");
    const SIZE: usize = {
        assert!(Out::SIZE.is_multiple_of(N));
        Out::SIZE / N
    };
}

impl<const N: usize> Projections<'_, N> {
    /// What `read` reads of each projection at its name, in order, or every name they lack.
    pub(crate) fn read<T>(
        self,
        context: &mut Context<'_>,
        mut read: impl FnMut(&Checkpoint, &mut Context<'_>) -> Result<T, LoadError>,
    ) -> Result<[T; N], LoadError> {
        let mut children = Children::default();
        let built = (self.names.iter())
            .map(|name| children.ask(context.field(name, name, |cx| read(self.from, cx))))
            .collect::<Result<Vec<_>, _>>()?;
        let built = children.node(built.into_iter().collect::<Option<Vec<T>>>())?;
        Ok(built.try_into().ok().expect("one value per projection"))
    }
}

/// Another handle to the same codes and scales, so a module's copy can outlive the borrow of the
/// tree.
impl<In, Out, E, S, B, C, Chips> Clone for BlockScaled<In, Out, E, S, B, C, Chips>
where
    In: AxisName,
    Out: AxisName,
    E: MaterializableScalar,
    S: MaterializableScalar,
    B: M,
    C: Copy,
    Chips: M,
{
    fn clone(&self) -> Self {
        // SAFETY: parameters are read-only; each alias names the same cells in the same order.
        let (weight, weight_scale) =
            unsafe { (self.weight.view().alias(), self.weight_scale.view().alias()) };
        Self::new(weight, weight_scale, self.contract)
    }
}

impl<In: AxisName, Out: AxisName, E: Scalar, S: Scalar, B: M, C, Chips: M, W, T>
    BlockScaled<In, Out, E, S, B, C, Chips, W, T>
{
    pub(crate) fn new(weight: W, weight_scale: T, contract: C) -> Self {
        Self {
            weight,
            weight_scale,
            contract,
            shape: PhantomData,
        }
    }
}

/// E4M3 codes under no contract, one FP32 scale per output row: its codes and scales as stored,
/// under `weight` and `weight_scale`; in a checkpoint a load quantizes, the codes and scales of
/// the BF16 weight stored under `weight`.
/// By hand, with the update below: one impl per weight form, where a derived impl is generic.
impl<'a, In: AxisName, Out: AxisName, Chips: M + 'static, W, T> Load<&'a Checkpoint>
    for BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>
where
    W: Load<&'a Checkpoint>
        + online::Unquantized<In, Out, Chips>
        + Load<<W as online::Unquantized<In, Out, Chips>>::Host>,
    T: Load<&'a Checkpoint> + Load<online::Scales<Out, Chips>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| match from.quantization() {
            None => {
                let mut children = Children::default();
                let weight = cx.field("weight", "weight", |cx| {
                    <W as Load<&Checkpoint>>::load(cx, from)
                });
                let weight = children.ask(weight)?;
                let scale = cx.field("weight_scale", "weight_scale", |cx| {
                    <T as Load<&Checkpoint>>::load(cx, from)
                });
                let scale = children.ask(scale)?;
                let (weight, scale) = children.node(weight.zip(scale))?;
                Ok(Self::new(weight, scale, ()))
            }
            Some(_) => {
                let (codes, scales) = Self::quantized(from, cx)?;
                let weight = cx.field("weight", "weight", |cx| W::load(cx, W::host(codes)))?;
                let scale = cx.field("weight_scale", "weight_scale", |cx| T::load(cx, scales))?;
                Ok(Self::new(weight, scale, ()))
            }
        })
    }
}

impl<'t, 's, In: AxisName, Out: AxisName, Chips: M + 'static, W, T>
    Load<(
        &'t mut BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>,
        &'s Checkpoint,
    )> for &'t mut BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>
where
    W: online::Unquantized<In, Out, Chips>,
    for<'u> &'u mut W: Load<(&'u mut W, &'s Checkpoint)>
        + Load<(&'u mut W, <W as online::Unquantized<In, Out, Chips>>::Host)>,
    for<'u> &'u mut T:
        Load<(&'u mut T, &'s Checkpoint)> + Load<(&'u mut T, online::Scales<Out, Chips>)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (
            &'t mut BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>,
            &'s Checkpoint,
        ),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| match from.quantization() {
            None => {
                cx.field("weight", "weight", |cx| {
                    <&mut W as Load<(&mut W, &Checkpoint)>>::load(cx, (&mut into.weight, from))
                })?;
                cx.field("weight_scale", "weight_scale", |cx| {
                    <&mut T as Load<(&mut T, &Checkpoint)>>::load(
                        cx,
                        (&mut into.weight_scale, from),
                    )
                })
                .map(drop)
            }
            Some(_) => {
                if let Some((codes, scales)) = cx.optional(|cx| {
                    BlockScaled::<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>::quantized(
                        from, cx,
                    )
                })? {
                    cx.field("weight", "weight", |cx| {
                        <&mut W as Load<_>>::load(cx, (&mut into.weight, W::host(codes)))
                    })?;
                    cx.field("weight_scale", "weight_scale", |cx| {
                        <&mut T as Load<_>>::load(cx, (&mut into.weight_scale, scales))
                    })?;
                }
                Ok(())
            }
        })?;
        Ok(into)
    }
}

impl<'a, 's, In: AxisName, Out: AxisName, Chips: M + 'static, W, T>
    Load<(
        &'a BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>,
        &'s Checkpoint,
    )> for BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>
where
    W: Load<&'s Checkpoint>
        + Load<&'a W>
        + Load<(&'a W, &'s Checkpoint)>
        + online::Unquantized<In, Out, Chips>
        + Load<<W as online::Unquantized<In, Out, Chips>>::Host>,
    T: Load<&'s Checkpoint>
        + Load<&'a T>
        + Load<(&'a T, &'s Checkpoint)>
        + Load<online::Scales<Out, Chips>>,
{
    fn load(
        context: &mut Context<'_>,
        (old, from): (
            &'a BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>,
            &'s Checkpoint,
        ),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| match from.quantization() {
            None => {
                let mut children = Children::default();
                let weight = cx.field("weight", "weight", |cx| W::load(cx, (&old.weight, from)));
                let weight = children.ask(weight)?;
                let scale = cx.field("weight_scale", "weight_scale", |cx| {
                    T::load(cx, (&old.weight_scale, from))
                });
                let scale = children.ask(scale)?;
                let (weight, scale) = children.node(weight.zip(scale))?;
                Ok(Self::new(weight, scale, ()))
            }
            Some(_) => match cx.optional(|cx| <Self as Load<&'s Checkpoint>>::load(cx, from))? {
                Some(value) => Ok(value),
                None => <Self as Load<&'a Self>>::load(cx, old),
            },
        })
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, W, T>
    BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>
{
    /// The codes and row scales the BF16 weight under `weight` quantizes to.
    fn quantized(
        from: &Checkpoint,
        context: &mut Context<'_>,
    ) -> Result<online::Quantized<In, Out, Chips>, LoadError>
    where
        W: online::Unquantized<In, Out, Chips>,
    {
        let weight = context.field("weight", "weight", |cx| W::read(from, cx))?;
        from.channel_scaled::<In, Out, Chips>(context, weight)
    }
}

/// E4M3 codes under no contract, one FP32 scale per output row, of the projections `names` as one
/// weight whose output rows are theirs in order: each part's codes and scales as stored, or those
/// a load quantizes its BF16 weight to.
impl<'a, In: AxisName, Out: AxisName, Chips: M + 'static, W, T, const N: usize>
    Load<Projections<'a, N>> for BlockScaled<In, Out, f8e4m3, f32, m![Out, 1 # 8], (), Chips, W, T>
where
    W: Load<online::Codes<In, Out, Chips>>,
    T: Load<online::Scales<Out, Chips>>,
{
    fn load(context: &mut Context<'_>, projections: Projections<'a, N>) -> Result<Self, LoadError> {
        let parts = projections.read(context, |from, cx| match from.quantization() {
            None => {
                let mut children = Children::default();
                let codes = cx.field("weight", "weight", |cx| {
                    from.host::<f8e4m3, m![{ Symbol<Part<Out, N>> }, In], _>(cx)
                });
                let codes = children.ask(codes)?;
                let scales = cx.field("weight_scale", "weight_scale", |cx| {
                    from.host::<f32, m![{ Symbol<Part<Out, N>> }, 1 # 8], _>(cx)
                });
                let scales = children.ask(scales)?;
                children.node(codes.zip(scales))
            }
            Some(_) => {
                let weight = cx.field("weight", "weight", |cx| {
                    from.unquantized::<In, Part<Out, N>>(cx)
                })?;
                from.channel_scaled::<In, Part<Out, N>, Chips>(cx, weight)
            }
        })?;
        /// Each chip's rows of every part in turn, `share` values a part on a chip.
        fn joined<D: Copy>(parts: &[Vec<D>], chips: usize, share: usize) -> Vec<D> {
            (0..chips)
                .flat_map(|chip| parts.iter().map(move |part| &part[chip * share..][..share]))
                .flatten()
                .copied()
                .collect()
        }
        let (codes, scales): (Vec<_>, Vec<_>) = (parts.into_iter())
            .map(|(codes, scales)| (codes.into_vec(), scales.into_vec()))
            .unzip();
        let rows = Part::<Out, N>::SIZE;
        let codes = HostTensor::from_vec(joined(&codes, Chips::SIZE, rows * In::SIZE));
        let scales = HostTensor::from_vec(joined(&scales, Chips::SIZE, rows * 8));
        let weight = context.field("weight", "", |cx| W::load(cx, codes))?;
        let scale = context.field("weight_scale", "", |cx| T::load(cx, scales))?;
        Ok(Self::new(weight, scale, ()))
    }
}

/// A weight in 128 x 128 blocks: its E4M3 codes as stored under `weight`, its FP32 block scales
/// under `weight_scale` laid out as [`fp8::Scales`].
impl<'a, In: AxisName, Out: AxisName, Chips: M + 'static, W, T> Load<&'a Checkpoint>
    for BlockScaled<In, Out, f8e4m3, f32, fp8::Scales<In, Out>, fp8::Block, Chips, W, T>
where
    W: Load<&'a Checkpoint>,
    T: Load<HostTensor<f32, m![{ Chips }, { fp8::Scales<In, Out> }]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let mut children = Children::default();
            let weight = children.ask(cx.field("weight", "weight", |cx| W::load(cx, from)))?;
            let scale = cx.field("weight_scale", "", |cx| {
                let scales = fp8::scales::<In, Out, Chips>(from, cx)?;
                T::load(cx, scales)
            });
            let scale = children.ask(scale)?;
            let (weight, scale) = children.node(weight.zip(scale))?;
            Ok(Self::new(weight, scale, fp8::Block))
        })
    }
}

/// The codes written in place, and the block scales laid out again: two rules of an update.
impl<'t, 's, In: AxisName, Out: AxisName, Chips: M + 'static, W, T>
    Load<(
        &'t mut BlockScaled<In, Out, f8e4m3, f32, fp8::Scales<In, Out>, fp8::Block, Chips, W, T>,
        &'s Checkpoint,
    )> for &'t mut BlockScaled<In, Out, f8e4m3, f32, fp8::Scales<In, Out>, fp8::Block, Chips, W, T>
where
    for<'u> &'u mut W: Load<(&'u mut W, &'s Checkpoint)>,
    for<'u> &'u mut T: Load<(
        &'u mut T,
        HostTensor<f32, m![{ Chips }, { fp8::Scales<In, Out> }]>,
    )>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (
            &'t mut BlockScaled<
                In,
                Out,
                f8e4m3,
                f32,
                fp8::Scales<In, Out>,
                fp8::Block,
                Chips,
                W,
                T,
            >,
            &'s Checkpoint,
        ),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.field("weight", "weight", |cx| {
                <&mut W as Load<_>>::load(cx, (&mut into.weight, from))
            })?;
            cx.field("weight_scale", "", |cx| {
                if let Some(host) = cx.optional(|cx| fp8::scales::<In, Out, Chips>(from, cx))? {
                    <&mut T as Load<_>>::load(cx, (&mut into.weight_scale, host))?;
                }
                Ok(())
            })
        })?;
        Ok(into)
    }
}

impl<'a, 's, In: AxisName, Out: AxisName, Chips: M + 'static, W, T>
    Load<(
        &'a BlockScaled<In, Out, f8e4m3, f32, fp8::Scales<In, Out>, fp8::Block, Chips, W, T>,
        &'s Checkpoint,
    )> for BlockScaled<In, Out, f8e4m3, f32, fp8::Scales<In, Out>, fp8::Block, Chips, W, T>
where
    W: Load<(&'a W, &'s Checkpoint)>,
    T: Load<HostTensor<f32, m![{ Chips }, { fp8::Scales<In, Out> }]>> + Load<&'a T>,
{
    fn load(
        context: &mut Context<'_>,
        (old, from): (
            &'a BlockScaled<In, Out, f8e4m3, f32, fp8::Scales<In, Out>, fp8::Block, Chips, W, T>,
            &'s Checkpoint,
        ),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let mut children = Children::default();
            let weight = cx.field("weight", "weight", |cx| W::load(cx, (&old.weight, from)));
            let weight = children.ask(weight)?;
            let scale = cx.field("weight_scale", "", |cx| {
                match cx.optional(|cx| {
                    let scales = fp8::scales::<In, Out, Chips>(from, cx)?;
                    T::load(cx, scales)
                })? {
                    Some(value) => Ok(value),
                    None => T::load(cx, &old.weight_scale),
                }
            });
            let scale = children.ask(scale)?;
            let (weight, scale) = children.node(weight.zip(scale))?;
            Ok(Self::new(weight, scale, fp8::Block))
        })
    }
}

/// An NVFP4 weight of a ModelOpt checkpoint: its packed E2M1 codes under `weight`, its E4M3 block
/// scales under `weight_scale`, and its tensor scales read by the late contract.
impl<'a, In: AxisName, Out: AxisName, A, X: Memory, W, T> Load<&'a Checkpoint>
    for Nvfp4<In, Out, nvfp4::Late<A, X>, W, T>
where
    W: Load<HostTensor<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
    T: Load<&'a Checkpoint>,
    nvfp4::Late<A, X>: Load<&'a Checkpoint>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| Self::read(from, cx, "weight"))
    }
}

/// An NVFP4 weight of a compressed-tensors checkpoint: its packed E2M1 codes under
/// `weight_packed`, its E4M3 block scales under `weight_scale`, and its tensor scale read by the
/// early contract.
impl<'a, In: AxisName, Out: AxisName, A, X: Memory, W, T> Load<&'a Checkpoint>
    for Nvfp4<In, Out, nvfp4::Early<A, X>, W, T>
where
    W: Load<HostTensor<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
    T: Load<&'a Checkpoint>,
    nvfp4::Early<A, X>: Load<&'a Checkpoint>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| Self::read(from, cx, "weight_packed"))
    }
}

/// The codes laid out again, one rule of an update; the block scales and the contract's leaves
/// written in place.
impl<'t, 's, In: AxisName, Out: AxisName, A, X: Memory, W, T>
    Load<(
        &'t mut Nvfp4<In, Out, nvfp4::Late<A, X>, W, T>,
        &'s Checkpoint,
    )> for &'t mut Nvfp4<In, Out, nvfp4::Late<A, X>, W, T>
where
    for<'u> &'u mut W: Load<(&'u mut W, Codes<In, Out>)>,
    for<'u> &'u mut T: Load<(&'u mut T, &'s Checkpoint)>,
    for<'u> &'u mut nvfp4::Late<A, X>: Load<(&'u mut nvfp4::Late<A, X>, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (
            &'t mut Nvfp4<In, Out, nvfp4::Late<A, X>, W, T>,
            &'s Checkpoint,
        ),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| into.update(from, cx, "weight"))?;
        Ok(into)
    }
}

impl<'t, 's, In: AxisName, Out: AxisName, A, X: Memory, W, T>
    Load<(
        &'t mut Nvfp4<In, Out, nvfp4::Early<A, X>, W, T>,
        &'s Checkpoint,
    )> for &'t mut Nvfp4<In, Out, nvfp4::Early<A, X>, W, T>
where
    for<'u> &'u mut W: Load<(&'u mut W, Codes<In, Out>)>,
    for<'u> &'u mut T: Load<(&'u mut T, &'s Checkpoint)>,
    for<'u> &'u mut nvfp4::Early<A, X>: Load<(&'u mut nvfp4::Early<A, X>, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (
            &'t mut Nvfp4<In, Out, nvfp4::Early<A, X>, W, T>,
            &'s Checkpoint,
        ),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| into.update(from, cx, "weight_packed"))?;
        Ok(into)
    }
}

/// An NVFP4 weight of a compressed-tensors checkpoint: its packed E2M1 codes under
/// `weight_packed`, its E4M3 block scales under `weight_scale`, and its tensor scale read by the
/// experimental summed contract.
impl<'a, In: AxisName, Out: AxisName, A, X: Memory, W, T> Load<&'a Checkpoint>
    for Nvfp4<In, Out, nvfp4::Summed<A, X>, W, T>
where
    W: Load<HostTensor<f4e2m1, m![{ Chip }, { m![Out, In] }]>>,
    T: Load<&'a Checkpoint>,
    nvfp4::Summed<A, X>: Load<&'a Checkpoint>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| Self::read(from, cx, "weight_packed"))
    }
}

impl<'t, 's, In: AxisName, Out: AxisName, A, X: Memory, W, T>
    Load<(
        &'t mut Nvfp4<In, Out, nvfp4::Summed<A, X>, W, T>,
        &'s Checkpoint,
    )> for &'t mut Nvfp4<In, Out, nvfp4::Summed<A, X>, W, T>
where
    for<'u> &'u mut W: Load<(&'u mut W, Codes<In, Out>)>,
    for<'u> &'u mut T: Load<(&'u mut T, &'s Checkpoint)>,
    for<'u> &'u mut nvfp4::Summed<A, X>: Load<(&'u mut nvfp4::Summed<A, X>, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (
            &'t mut Nvfp4<In, Out, nvfp4::Summed<A, X>, W, T>,
            &'s Checkpoint,
        ),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| into.update(from, cx, "weight_packed"))?;
        Ok(into)
    }
}

impl<'a, 's, In: AxisName, Out: AxisName, A, X: Memory, W, T>
    Load<(&'a Nvfp4<In, Out, nvfp4::Late<A, X>, W, T>, &'s Checkpoint)>
    for Nvfp4<In, Out, nvfp4::Late<A, X>, W, T>
where
    W: Load<Codes<In, Out>> + Load<&'a W>,
    T: Load<(&'a T, &'s Checkpoint)>,
    nvfp4::Late<A, X>: Load<(&'a nvfp4::Late<A, X>, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (old, from): (&'a Nvfp4<In, Out, nvfp4::Late<A, X>, W, T>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| old.replace(from, cx, "weight"))
    }
}

impl<'a, 's, In: AxisName, Out: AxisName, A, X: Memory, W, T>
    Load<(&'a Nvfp4<In, Out, nvfp4::Early<A, X>, W, T>, &'s Checkpoint)>
    for Nvfp4<In, Out, nvfp4::Early<A, X>, W, T>
where
    W: Load<Codes<In, Out>> + Load<&'a W>,
    T: Load<(&'a T, &'s Checkpoint)>,
    nvfp4::Early<A, X>: Load<(&'a nvfp4::Early<A, X>, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (old, from): (&'a Nvfp4<In, Out, nvfp4::Early<A, X>, W, T>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| old.replace(from, cx, "weight_packed"))
    }
}

impl<'a, 's, In: AxisName, Out: AxisName, A, X: Memory, W, T>
    Load<(
        &'a Nvfp4<In, Out, nvfp4::Summed<A, X>, W, T>,
        &'s Checkpoint,
    )> for Nvfp4<In, Out, nvfp4::Summed<A, X>, W, T>
where
    W: Load<Codes<In, Out>> + Load<&'a W>,
    T: Load<(&'a T, &'s Checkpoint)>,
    nvfp4::Summed<A, X>: Load<(&'a nvfp4::Summed<A, X>, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (old, from): (
            &'a Nvfp4<In, Out, nvfp4::Summed<A, X>, W, T>,
            &'s Checkpoint,
        ),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| old.replace(from, cx, "weight_packed"))
    }
}

/// An NVFP4 [`BlockScaled`] weight under contract `C`.
type Nvfp4<In, Out, C, W, T> =
    BlockScaled<In, Out, f4e2m1, f8e4m3, nvfp4::Scales<In, Out>, C, Chip, W, T>;

/// The host value of an NVFP4 weight's codes.
type Codes<In, Out> = HostTensor<f4e2m1, m![{ Chip }, { m![Out, In] }]>;

impl<In: AxisName, Out: AxisName, C, W, T> Nvfp4<In, Out, C, W, T> {
    /// The codes under `codes`, the block scales and the contract, absent names reported
    /// together.
    pub(crate) fn read<'a>(
        from: &'a Checkpoint,
        context: &mut Context<'_>,
        codes: &str,
    ) -> Result<Self, LoadError>
    where
        W: Load<Codes<In, Out>>,
        T: Load<&'a Checkpoint>,
        C: Load<&'a Checkpoint>,
    {
        let mut children = Children::default();
        let weight = context.field("weight", codes, |cx| {
            let codes = nvfp4::codes::<Chip, In, Out>(from, cx)?;
            W::load(cx, codes)
        });
        let weight = children.ask(weight)?;
        let scale = context.field("weight_scale", "weight_scale", |cx| T::load(cx, from));
        let scale = children.ask(scale)?;
        let contract = children.ask(context.field("contract", "", |cx| C::load(cx, from)))?;
        let parts = weight.zip(scale).zip(contract);
        children.node(parts).map(|((w, s), c)| Self::new(w, s, c))
    }

    /// The codes under `codes` written once all arrived, then the block scales and the
    /// contract's leaves in place.
    pub(crate) fn update<'s>(
        &mut self,
        from: &'s Checkpoint,
        context: &mut Context<'_>,
        codes: &str,
    ) -> Result<(), LoadError>
    where
        for<'u> &'u mut W: Load<(&'u mut W, Codes<In, Out>)>,
        for<'u> &'u mut T: Load<(&'u mut T, &'s Checkpoint)>,
        for<'u> &'u mut C: Load<(&'u mut C, &'s Checkpoint)>,
    {
        context.field("weight", codes, |cx| {
            if let Some(host) = cx.optional(|cx| nvfp4::codes::<Chip, In, Out>(from, cx))? {
                <&mut W as Load<_>>::load(cx, (&mut self.weight, host))?;
            }
            Ok(())
        })?;
        context.field("weight_scale", "weight_scale", |cx| {
            <&mut T as Load<_>>::load(cx, (&mut self.weight_scale, from))
        })?;
        context
            .field("contract", "", |cx| {
                <&mut C as Load<_>>::load(cx, (&mut self.contract, from))
            })
            .map(drop)
    }

    pub(crate) fn replace<'a, 's>(
        &'a self,
        from: &'s Checkpoint,
        context: &mut Context<'_>,
        codes: &str,
    ) -> Result<Self, LoadError>
    where
        W: Load<Codes<In, Out>> + Load<&'a W>,
        T: Load<(&'a T, &'s Checkpoint)>,
        C: Load<(&'a C, &'s Checkpoint)>,
    {
        let mut children = Children::default();
        let weight = context.field("weight", codes, |cx| {
            match cx.optional(|cx| {
                let codes = nvfp4::codes::<Chip, In, Out>(from, cx)?;
                W::load(cx, codes)
            })? {
                Some(value) => Ok(value),
                None => W::load(cx, &self.weight),
            }
        });
        let weight = children.ask(weight)?;
        let scale = context.field("weight_scale", "weight_scale", |cx| {
            T::load(cx, (&self.weight_scale, from))
        });
        let scale = children.ask(scale)?;
        let contract = children
            .ask(context.field("contract", "", |cx| C::load(cx, (&self.contract, from))))?;
        let parts = weight.zip(scale).zip(contract);
        children.node(parts).map(|((w, s), c)| Self::new(w, s, c))
    }
}

/// Retained parameter of shape `S` on chips `Chips`, held as `T`: its BF16 HBM tensor, a borrow
/// of it in a borrowed tree, or the codes and scales of a quantized form.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(T))]
pub struct Weight<S: M, Chips: M = m![1], T = HbmTensor<bf16, Chips, S>> {
    #[load(rename = "")]
    tensor: T,
    shape: PhantomData<fn() -> (S, Chips)>,
}

impl<S: M, Chips: M, T> Weight<S, Chips, T> {
    /// Retain the tensor, owned or borrowed, without copying or adding layout constraints.
    pub const fn new(tensor: T) -> Self {
        Self {
            tensor,
            shape: PhantomData,
        }
    }

    /// The retained tensor itself, for a parameter form that holds it directly.
    pub fn into_tensor(self) -> T {
        self.tensor
    }

    /// The form the parameter is held in.
    pub fn held(&self) -> &T {
        &self.tensor
    }

    /// Borrow the retained BF16 tensor, owned or borrowed by the tree.
    pub fn tensor(&self) -> &HbmTensor<bf16, Chips, S>
    where
        T: Borrow<HbmTensor<bf16, Chips, S>>,
    {
        self.tensor.borrow()
    }
}

/// A parameter whose value is built on host, as a computed one's is, held as its tensor is.
impl<S: M + 'static, Chips: M + 'static, E: M, T> Load<HostTensor<bf16, E>> for Weight<S, Chips, T>
where
    T: Load<HostTensor<bf16, E>>,
{
    fn load(context: &mut Context<'_>, host: HostTensor<bf16, E>) -> Result<Self, LoadError> {
        T::load(context, host).map(|tensor| Self {
            tensor,
            shape: PhantomData,
        })
    }
}

impl<'t, S: M + 'static, Chips: M + 'static, E: M, T>
    Load<(&'t mut Weight<S, Chips, T>, HostTensor<bf16, E>)> for &'t mut Weight<S, Chips, T>
where
    for<'u> &'u mut T: Load<(&'u mut T, HostTensor<bf16, E>)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, host): (&'t mut Weight<S, Chips, T>, HostTensor<bf16, E>),
    ) -> Result<Self, LoadError> {
        <&mut T as Load<(&mut T, HostTensor<bf16, E>)>>::load(context, (&mut into.tensor, host))?;
        Ok(into)
    }
}

/// A parameter from a function of its host value, held as its tensor is: only a tensor that holds
/// values calls it.
impl<'f, S: M + 'static, Chips: M + 'static, E: M, T>
    Load<&'f (dyn Fn() -> Result<HostTensor<bf16, E>, LoadError> + 'f)> for Weight<S, Chips, T>
where
    T: Load<&'f (dyn Fn() -> Result<HostTensor<bf16, E>, LoadError> + 'f)>,
{
    fn load(
        context: &mut Context<'_>,
        build: &'f (dyn Fn() -> Result<HostTensor<bf16, E>, LoadError> + 'f),
    ) -> Result<Self, LoadError> {
        T::load(context, build).map(|tensor| Self {
            tensor,
            shape: PhantomData,
        })
    }
}

/// The parameter reads as the tensor it holds, as an op that takes any held form borrows it.
impl<S: M, Chips: M, T: Borrow<HbmTensor<bf16, Chips, S>>> Borrow<HbmTensor<bf16, Chips, S>>
    for Weight<S, Chips, T>
{
    fn borrow(&self) -> &HbmTensor<bf16, Chips, S> {
        self.tensor.borrow()
    }
}

/// Another handle to the same parameter, so a module's copy can outlive the borrow of the tree.
impl<S: M, Chips: M> Clone for Weight<S, Chips> {
    fn clone(&self) -> Self {
        // SAFETY: parameters are read-only; the alias names the same cells in the same order.
        Self::new(unsafe { self.tensor.view().alias() })
    }
}

impl<S: M, Chips: M, T> Clone for Weight<S, Chips, &T> {
    fn clone(&self) -> Self {
        Self::new(self.tensor)
    }
}
