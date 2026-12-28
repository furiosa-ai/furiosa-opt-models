//! Elementwise arithmetic over a checked, initialized prefix of a row allocation, plus generic
//! DM/VRF `Divide` and shared binary FP32 kernels.

use super::Float;
use super::add::Add;
use super::prefix::windows;
use super::subtract::Subtract;
use super::sum::Windowed;
use crate::Module;
use crate::ops::primitives::method::{Direct, Target, TensorUnit};
use crate::ops::primitives::{
    Contramap, Interleave, Map, Ordered, Packets, ZipWith, innermost_divisible,
};
use crate::tensor::live::{BlockPrefix, Live};
use crate::tensor::map::ConstMapping;
use furiosa_opt_std::prelude::*;

/// Elementwise quotient of two tensors in a common DM layout or DM by VRF.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Divide;

impl<'a, 'b, const T: Tu, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static, Unit>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>)>
    for Target<Divide, DmTensor<DstD, X, C, S, E>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>),
    ) -> Self::Output {
        streamed::<{ Op::Divide }, T, Unit, _, _, _, _, _, _>(device, lhs, rhs)
    }
}

impl<'a, 'b, const T: Tu, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static, Y: M, Unit>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for Target<Divide, DmTensor<DstD, X, C, S, E>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        Map::<Self::Output, Packets<m![{ E } / 8], m![{ E } % 8]>>::on(Unit::default(), |x| {
            x.narrow().div(rhs).widen()
        })
        .forward(device, lhs.view())
    }
}

/// The padding of a row's columns is not read.
impl<
    'a,
    'b,
    const T: Tu,
    D: Float,
    DstD: Float,
    X: M,
    C: M,
    S: M,
    RowE: M + 'static,
    ColE: M + 'static,
    Pad: Count + 'static,
    const KIND: PaddingKind,
    Y: M,
    Unit,
>
    Module<(
        DmTensorView<'a, D, X, C, S, Pair<RowE, Padding<ColE, Pad, KIND>>>,
        &'b VrfTensor<f32, X, C, S, Y>,
    )> for Target<Divide, DmTensor<DstD, X, C, S, Pair<RowE, ColE>>, Direct<Unit>>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, X, C, S, Pair<RowE, ColE>>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            DmTensorView<'a, D, X, C, S, Pair<RowE, Padding<ColE, Pad, KIND>>>,
            &'b VrfTensor<f32, X, C, S, Y>,
        ),
    ) -> Self::Output {
        const { assert!(ColE::SIZE > 0 && ColE::SIZE.is_multiple_of(8)) };
        Map::<Self::Output, Packets<m![{ RowE }, { ColE } / 8], m![{ ColE } % 8]>>::on(
            Unit::default(),
            |x| x.narrow().div(rhs).widen(),
        )
        .forward(device, lhs)
    }
}

/// Fused elementwise `a * scale + b` with a VRF scale operand, widened to FP32 and rounded once.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ScaleAdd;

impl<'a, 'b, 'c, D: Float, X: M, C: M, S: M, E: ConstMapping + 'static, Y: M>
    Module<(
        &'a DmTensor<D, X, C, S, E>,
        &'b VrfTensor<f32, X, C, S, Y>,
        &'c DmTensor<D, X, C, S, E>,
    )> for ScaleAdd
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (a, scale, b): (
            &'a DmTensor<D, X, C, S, E>,
            &'b VrfTensor<f32, X, C, S, Y>,
            &'c DmTensor<D, X, C, S, E>,
        ),
    ) -> Self::Output {
        Target::<Self, Self::Output>::default().forward(device, (a, scale, b))
    }
}

impl<'a, 'b, 'c, const T: Tu, InD, DstD, X: M, C: M, S: M, E, Y: M, Unit>
    Module<(
        &'a DmTensor<InD, X, C, S, E>,
        &'b VrfTensor<f32, X, C, S, Y>,
        &'c DmTensor<InD, X, C, S, E>,
    )> for Target<ScaleAdd, DmTensor<DstD, X, C, S, E>, Direct<Unit>>
where
    InD: Float,
    DstD: Float,
    E: ConstMapping + 'static,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (a, scale, b): (
            &'a DmTensor<InD, X, C, S, E>,
            &'b VrfTensor<f32, X, C, S, Y>,
            &'c DmTensor<InD, X, C, S, E>,
        ),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        let (unit, terms) = (Unit::default(), (a.view(), b.view(), scale));
        if const { InD::BITS == 16 && innermost_divisible(E::MAP, 64) } {
            ZipWith::<Self::Output, Interleave<m![{ E } / 64], m![{ E } % 64 / 16], 16>>::on(
                unit,
                |pair, scale| pair.mul(scale, ()).zip_add(),
            )
            .forward(device, terms)
        } else if const { InD::BITS == 16 && innermost_divisible(E::MAP, 16) } {
            ZipWith::<Self::Output, Interleave<m![{ E } / 16], m![1], 16>>::on(
                unit,
                |pair, scale| pair.mul(scale, ()).zip_add(),
            )
            .forward(device, terms)
        } else {
            ZipWith::<Self::Output, Interleave<m![{ E } / 8]>>::on(unit, |pair, scale| {
                pair.mul(scale, ()).zip_add()
            })
            .forward(device, terms)
        }
    }
}

type Shape<R, W> = m![R, W];
type Operands<'a, D, R, W, C, B> = BlockPrefix<
    (
        &'a HbmTensor<D, C, Shape<R, W>>,
        &'a HbmTensor<D, C, Shape<R, W>>,
    ),
    R,
    B,
>;

impl<D: super::Float, R: AxisName, W: AxisName, C: M, B: AxisName>
    Module<&Operands<'_, D, R, W, C, B>> for Subtract
{
    type Output = Live<HbmTensor<D, C, Shape<R, W>>, R>;

    fn forward(&self, device: &mut Device, input: &Operands<'_, D, R, W, C, B>) -> Self::Output {
        let result = Windowed::<Shape<R, W>, Shape<B, W>>::map_windows(
            *input.value(),
            device,
            windows::<R, W, B, _>(input),
            self,
        );
        input.interval().with(result)
    }
}

impl<D: super::Float, R: AxisName, W: AxisName, C: M, B: AxisName>
    Module<&Operands<'_, D, R, W, C, B>> for Add
{
    type Output = Live<HbmTensor<D, C, Shape<R, W>>, R>;

    fn forward(&self, device: &mut Device, input: &Operands<'_, D, R, W, C, B>) -> Self::Output {
        let result = Windowed::<Shape<R, W>, Shape<B, W>>::map_windows(
            *input.value(),
            device,
            windows::<R, W, B, _>(input),
            self,
        );
        input.interval().with(result)
    }
}

/// An operator of two FP32 values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, core::marker::ConstParamTy)]
pub(super) enum Op {
    Add,
    Subtract,
    Multiply,
    Divide,
}

/// `OP` of two tensors that both stream from data memory.
pub(super) fn streamed<
    const OP: Op,
    const T: Tu,
    Unit,
    D: Float,
    DstD: Float,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
>(
    device: &mut Device,
    lhs: &DmTensor<D, X, C, S, E>,
    rhs: &DmTensor<D, X, C, S, E>,
) -> DmTensor<DstD, X, C, S, E>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    ZipWith::<DmTensor<DstD, X, C, S, E>, Interleave<m![{ E } / 8]>>::eights(
        Unit::default(),
        |pair, ()| {
            let pair = pair.narrow();
            match OP {
                Op::Add => pair.zip_add(),
                Op::Subtract => pair.zip_sub(),
                Op::Multiply => pair.zip_mul(),
                Op::Divide => pair.zip_div(),
            }
            .widen()
        },
    )
    .forward(device, (lhs.view(), rhs.view(), ()))
}

/// `OP` of a tensor in data memory and one in registers.
pub(super) fn held<
    const OP: Op,
    const T: Tu,
    Unit,
    D: Float,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
    Y: M,
>(
    device: &mut Device,
    lhs: &DmTensor<D, X, C, S, E>,
    rhs: &VrfTensor<f32, X, C, S, Y>,
) -> DmTensor<f32, X, C, S, E>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    const {
        assert!(
            !matches!(OP, Op::Divide),
            "`Divide` divides by registers itself"
        )
    };
    Map::<DmTensor<f32, X, C, S, E>, Packets<m![{ E } / 8], m![{ E } % 8]>>::on(
        Unit::default(),
        |x| {
            let x = x.narrow();
            match OP {
                Op::Add => x.add(rhs),
                Op::Subtract => x.sub(rhs),
                Op::Multiply | Op::Divide => x.mul(rhs),
            }
            .widen()
        },
    )
    .forward(device, lhs.view())
}

/// `src` in FP32, past no stage of the vector engine.
pub(super) fn widen<const T: Tu, Unit, X: M, C: M, S: M, E: M>(
    device: &mut Device,
    src: &DmTensor<bf16, X, C, S, E>,
) -> DmTensor<f32, X, C, S, E>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    Contramap::<DmTensor<_, _, _, _, _>, Ordered<Packets<m![{ E } / 8], m![{ E } % 8]>, Unit>>::new(
    )
    .forward(device, src.view())
}

#[cfg(test)]
mod tests {
    use super::{Add, Subtract};
    use crate::Module;
    use crate::ops::functional::activation::elementwise::subtract::tests::{
        Chips, Host, Part, ReferenceFeatures, rounding_terms,
    };
    use crate::ops::functional::embedding::scatter::Store;
    use crate::tensor::{live::BlockPrefix, scalar::Value};
    use furiosa_opt_std::{prelude::*, runtime::launch};

    axes![Capacity = 256, Block = 64];
    type Input = Part<Capacity, ReferenceFeatures>;

    #[device(chip = 4)]
    fn arithmetic(
        device: &mut Device,
        (left, right): (&Input, &Input),
        blocks: &Value<Chips>,
        (sum, difference): (&mut Input, &mut Input),
    ) {
        let prefix = BlockPrefix::<(), Capacity, Block>::read(blocks);
        let operands = prefix.with((left, right));
        let added = Add.forward(&mut *device, &operands);
        let subtracted = Subtract.forward(&mut *device, &operands);
        Store.forward(&mut *device, (&prefix.with(added.value()), sum));
        Store.forward(device, (&prefix.with(subtracted.value()), difference));
    }

    /// Every initialized result bit has the ordinary BF16 rounding. NaN source suffixes are
    /// unread, and initialized destination suffixes are unchanged, including an empty prefix.
    #[tokio::test(flavor = "current_thread")]
    async fn computes_and_stores_only_initialized_rows() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(arithmetic.topology());
        let elements = Capacity::SIZE * ReferenceFeatures::SIZE;
        let (left, right) = rounding_terms(elements);
        let sentinel = bf16::from_f32(-9.0);
        for rows in [0, 64, 128, 192, Capacity::SIZE] {
            let active = rows * ReferenceFeatures::SIZE;
            let prefix = BlockPrefix::<(), Capacity, Block>::try_over(rows).unwrap();
            let mut source_left = left.clone();
            let mut source_right = right.clone();
            for chip in 0..4 {
                source_left[chip * elements + active..(chip + 1) * elements]
                    .fill(bf16::from_f32(f32::NAN));
                source_right[chip * elements + active..(chip + 1) * elements]
                    .fill(bf16::from_f32(f32::NAN));
            }
            let source_left: Input = Host::<Capacity, ReferenceFeatures>::from_vec(source_left)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let source_right: Input = Host::<Capacity, ReferenceFeatures>::from_vec(source_right)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let mut added: Input =
                Host::<Capacity, ReferenceFeatures>::from_vec(vec![sentinel; 4 * elements])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let mut subtracted: Input =
                Host::<Capacity, ReferenceFeatures>::from_vec(vec![sentinel; 4 * elements])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let blocks: Value<Chips> =
                HostTensor::<i32, m![1]>::from_vec([i32::try_from(prefix.blocks()).unwrap()])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            launch(
                arithmetic,
                (
                    &mut device,
                    (&source_left, &source_right),
                    &blocks,
                    (&mut added, &mut subtracted),
                ),
            )
            .await
            .unwrap();
            let added = added
                .to_host::<m![{ Chips }, Capacity, ReferenceFeatures]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let subtracted = subtracted
                .to_host::<m![{ Chips }, Capacity, ReferenceFeatures]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for index in 0..4 * elements {
                let initialized = index % elements < active;
                let want_sum = if initialized {
                    bf16::from_f32(left[index].to_f32() + right[index].to_f32())
                } else {
                    sentinel
                };
                let want_difference = if initialized {
                    bf16::from_f32(left[index].to_f32() - right[index].to_f32())
                } else {
                    sentinel
                };
                assert_eq!(
                    added[index].to_bits(),
                    want_sum.to_bits(),
                    "sum at {rows} rows, element {index}"
                );
                assert_eq!(
                    subtracted[index].to_bits(),
                    want_difference.to_bits(),
                    "difference at {rows} rows, element {index}"
                );
            }
        }
    }
}
