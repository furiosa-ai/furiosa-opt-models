//! OCP microscaling linear projections: `32x32` UE8M0 MXFP8 and `1x32` UE8M0 MXFP4 weights.
//!
//! Activations quantize per `1x32` UE8M0 FP8 block; because UE8M0 scales are exact powers of two
//! and BF16 holds 7 mantissa bits (vs 3 in E4M3 and 1 in E2M1), restored codes times UE8M0 scales
//! represent every finite product bit-exactly in BF16 before FP32-accumulated contraction.

use crate::functional::linear::{Linear, linear};
use crate::functional::quantization::quantize;
use crate::primitives::order::{Lanes as _, Looked, Packets};
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::layout::{BroadcastClusters as Cluster, Single};
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::{hbm, prelude::*, view};

type Codes32<D, Out, In, C> = DmTensor<D, C, Cluster, m![Out % 32 # 256], m![In / 32, In % 32]>;
type Scales32<D, Out, In, C> = DmTensor<D, C, Cluster, m![Out % 32 # 256], m![In / 32]>;
type Scales32Vrf<Out, In, C> = VrfTensor<f32, C, Cluster, m![Out % 32 # 256], m![In / 32]>;
type Order32<In> =
    Packets<m![In / 32, In % 32 / 8], m![In % 8], m![In % 8], m![In / 32], m![In % 32]>;

impl<In: AxisName, Out: AxisName, R: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![R, In]>,
        &Scaled<
            HbmTensor<f8e4m3, C, m![Out, In]>,
            HbmTensor<bf16, C, m![Out / 32, In / 32]>,
            { Quantization::MXFP8 },
        >,
        &(),
        &mut HbmTensor<bf16, C, m![R, Out]>,
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        const {
            assert!(
                In::SIZE > 0
                    && In::SIZE.is_multiple_of(32)
                    && Out::SIZE > 0
                    && Out::SIZE.is_multiple_of(32)
            );
        };
        let (input, weight, (), output) = self;
        let act: HbmTensor<bf16, C, m![R, In]> = quantize(&mut *device, (input, [(); 32]));
        let mut restored: HbmTensor<bf16, C, m![Out / 32, Out % 32, In / 32, In % 32]> = hbm();
        let codes = view::relabel::<
            HbmTensorView<'_, f8e4m3, C, m![Out / 32, Out % 32, In / 32, In % 32]>,
            _,
        >(weight.codes.view());
        for block in 0..Out::SIZE / 32 {
            let block_codes = contramap::<Codes32<f8e4m3, Out, In, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![Out / 32],
                    1,
                    m![Out / 32 = 1 # (Out / 32), Out % 32, In / 32, In % 32],
                    _,
                >(codes.clone(), block),
            );
            let block_scales = contramap::<
                DmTensor<bf16, C, Cluster, m![256], m![In / 32]>,
                { Transport::Tdma },
                (),
                _,
            >(
                &mut *device,
                view::tile::<m![Out / 32], 1, m![Out / 32 = 1 # (Out / 32), In / 32], _>(
                    weight.scales.view(),
                    block,
                ),
            );
            let held_all = contramap::<
                VrfTensor<f32, C, Cluster, m![256], m![In / 32]>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(&mut *device, block_scales.view());
            let held: Scales32Vrf<Out, In, C> = view::relabel(held_all);
            let dequant: Codes32<bf16, Out, In, C> = map(
                &mut *device,
                Map::<Codes32<bf16, Out, In, C>, Order32<In>>::on(|x| x.fp(|x| x.mul(&held))),
                block_codes.view(),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    dequant.view(),
                    view::tile::<
                        m![Out / 32],
                        1,
                        m![Out / 32 = 1 #{!} (Out / 32), Out % 32, In / 32, In % 32],
                        _,
                    >(restored.view_mut(), block),
                ),
            );
        }
        let restored: HbmTensor<bf16, C, m![Out, In]> = view::relabel(restored);
        linear(device, (&act, &restored, &(), output));
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![R, In]>,
        &Scaled<
            HbmTensor<f8e4m3, C, m![Out, In]>,
            HbmTensor<bf16, C, m![Out / 32, In / 32]>,
            { Quantization::MXFP8 },
        >,
        &(),
    )
{
    type Output = HbmTensor<bf16, C, m![R, Out]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        let mut output = hbm();
        linear(device, (input, weight, bias, &mut output));
        output
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![R, In]>,
        &Scaled<
            &HbmTensor<f4e2m1, C, m![Out, In]>,
            &HbmTensor<bf16, C, m![Out, In / 32]>,
            { Quantization::MXFP4 },
        >,
        &(),
        &mut HbmTensor<bf16, C, m![R, Out]>,
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        const {
            assert!(
                In::SIZE > 0
                    && In::SIZE.is_multiple_of(32)
                    && Out::SIZE > 0
                    && Out::SIZE.is_multiple_of(32)
            );
        };
        let (input, weight, (), output) = self;
        let act: HbmTensor<bf16, C, m![R, In]> = quantize(&mut *device, (input, [(); 32]));
        let mut restored: HbmTensor<bf16, C, m![Out / 32, Out % 32, In / 32, In % 32]> = hbm();
        let codes = view::relabel::<
            HbmTensorView<'_, f4e2m1, C, m![Out / 32, Out % 32, In / 32, In % 32]>,
            _,
        >(weight.codes.view());
        let scales = view::relabel::<HbmTensorView<'_, bf16, C, m![Out / 32, Out % 32, In / 32]>, _>(
            weight.scales.view(),
        );
        for block in 0..Out::SIZE / 32 {
            let block_codes = contramap::<Codes32<f4e2m1, Out, In, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![Out / 32],
                    1,
                    m![Out / 32 = 1 # (Out / 32), Out % 32, In / 32, In % 32],
                    _,
                >(codes.clone(), block),
            );
            let block_scales = contramap::<Scales32<bf16, Out, In, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<m![Out / 32], 1, m![Out / 32 = 1 # (Out / 32), Out % 32, In / 32], _>(
                    scales.clone(),
                    block,
                ),
            );
            let held = contramap::<Scales32Vrf<Out, In, C>, { Transport::Direct(Tu::Sub) }, (), _>(
                &mut *device,
                block_scales.view(),
            );
            let dequant: Codes32<bf16, Out, In, C> = map(
                &mut *device,
                Map::<Codes32<bf16, Out, In, C>, Looked<f8e4m3, Order32<In>>>::looked(|x| {
                    x.fp(|x| x.mul(&held))
                }),
                block_codes.view(),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    dequant.view(),
                    view::tile::<
                        m![Out / 32],
                        1,
                        m![Out / 32 = 1 #{!} (Out / 32), Out % 32, In / 32, In % 32],
                        _,
                    >(restored.view_mut(), block),
                ),
            );
        }
        let restored: HbmTensor<bf16, C, m![Out, In]> = view::relabel(restored);
        linear(device, (&act, &restored, &(), output));
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![R, In]>,
        &Scaled<
            &HbmTensor<f4e2m1, C, m![Out, In]>,
            &HbmTensor<bf16, C, m![Out, In / 32]>,
            { Quantization::MXFP4 },
        >,
        &(),
    )
{
    type Output = HbmTensor<bf16, C, m![R, Out]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        let mut output = hbm();
        linear(device, (input, weight, bias, &mut output));
        output
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![R, In]>,
        &Scaled<
            HbmTensor<f4e2m1, C, m![Out, In]>,
            HbmTensor<bf16, C, m![Out, In / 32]>,
            { Quantization::MXFP4 },
        >,
        &(),
        &mut HbmTensor<bf16, C, m![R, Out]>,
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (input, weight, bias, output) = self;
        let borrowed = Scaled::<_, _, { Quantization::MXFP4 }> {
            codes: &weight.codes,
            scales: &weight.scales,
            extra: (),
        };
        linear(device, (input, &borrowed, bias, output));
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![R, In]>,
        &Scaled<
            HbmTensor<f4e2m1, C, m![Out, In]>,
            HbmTensor<bf16, C, m![Out, In / 32]>,
            { Quantization::MXFP4 },
        >,
        &(),
    )
{
    type Output = HbmTensor<bf16, C, m![R, Out]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        let mut output = hbm();
        linear(device, (input, weight, bias, &mut output));
        output
    }
}

/// Single-row (`B = 1` decode) `32x32` UE8M0 MXFP8 linear projection.
impl<In: AxisName, Out: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![In]>,
        &Scaled<
            HbmTensor<f8e4m3, C, m![Out, In]>,
            HbmTensor<bf16, C, m![Out / 32, In / 32]>,
            { Quantization::MXFP8 },
        >,
        &(),
    )
{
    type Output = HbmTensor<bf16, C, m![Out]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(
                In::SIZE > 0
                    && In::SIZE.is_multiple_of(32)
                    && Out::SIZE > 0
                    && Out::SIZE.is_multiple_of(32)
            );
        };
        let (input, weight, ()) = self;
        let row_in = view::alias::<m![Single, In], _, _, _>(input);
        let act_2d: HbmTensor<bf16, C, m![Single, In]> =
            quantize(&mut *device, (&*row_in, [(); 32]));
        let act: HbmTensor<bf16, C, m![In]> = view::relabel(act_2d);
        let mut restored: HbmTensor<bf16, C, m![Out / 32, Out % 32, In / 32, In % 32]> = hbm();
        let codes = view::relabel::<
            HbmTensorView<'_, f8e4m3, C, m![Out / 32, Out % 32, In / 32, In % 32]>,
            _,
        >(weight.codes.view());
        for block in 0..Out::SIZE / 32 {
            let block_codes = contramap::<Codes32<f8e4m3, Out, In, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![Out / 32],
                    1,
                    m![Out / 32 = 1 # (Out / 32), Out % 32, In / 32, In % 32],
                    _,
                >(codes.clone(), block),
            );
            let block_scales = contramap::<
                DmTensor<bf16, C, Cluster, m![256], m![In / 32]>,
                { Transport::Tdma },
                (),
                _,
            >(
                &mut *device,
                view::tile::<m![Out / 32], 1, m![Out / 32 = 1 # (Out / 32), In / 32], _>(
                    weight.scales.view(),
                    block,
                ),
            );
            let held_all = contramap::<
                VrfTensor<f32, C, Cluster, m![256], m![In / 32]>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(&mut *device, block_scales.view());
            let held: Scales32Vrf<Out, In, C> = view::relabel(held_all);
            let dequant: Codes32<bf16, Out, In, C> = map(
                &mut *device,
                Map::<Codes32<bf16, Out, In, C>, Order32<In>>::on(|x| x.fp(|x| x.mul(&held))),
                block_codes.view(),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    dequant.view(),
                    view::tile::<
                        m![Out / 32],
                        1,
                        m![Out / 32 = 1 #{!} (Out / 32), Out % 32, In / 32, In % 32],
                        _,
                    >(restored.view_mut(), block),
                ),
            );
        }
        let restored: HbmTensor<bf16, C, m![Out, In]> = view::relabel(restored);
        linear(device, (&act, &restored, &()))
    }
}

impl<In: AxisName, Out: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![In]>,
        &Scaled<
            &HbmTensor<f4e2m1, C, m![Out, In]>,
            &HbmTensor<bf16, C, m![Out, In / 32]>,
            { Quantization::MXFP4 },
        >,
        &(),
    )
{
    type Output = HbmTensor<bf16, C, m![Out]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(
                In::SIZE > 0
                    && In::SIZE.is_multiple_of(32)
                    && Out::SIZE > 0
                    && Out::SIZE.is_multiple_of(32)
            );
        };
        let (input, weight, ()) = self;
        let row_in = view::alias::<m![Single, In], _, _, _>(input);
        let act_2d: HbmTensor<bf16, C, m![Single, In]> =
            quantize(&mut *device, (&*row_in, [(); 32]));
        let act: HbmTensor<bf16, C, m![In]> = view::relabel(act_2d);
        let mut restored: HbmTensor<bf16, C, m![Out / 32, Out % 32, In / 32, In % 32]> = hbm();
        let codes = view::relabel::<
            HbmTensorView<'_, f4e2m1, C, m![Out / 32, Out % 32, In / 32, In % 32]>,
            _,
        >(weight.codes.view());
        let scales = view::relabel::<HbmTensorView<'_, bf16, C, m![Out / 32, Out % 32, In / 32]>, _>(
            weight.scales.view(),
        );
        for block in 0..Out::SIZE / 32 {
            let block_codes = contramap::<Codes32<f4e2m1, Out, In, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![Out / 32],
                    1,
                    m![Out / 32 = 1 # (Out / 32), Out % 32, In / 32, In % 32],
                    _,
                >(codes.clone(), block),
            );
            let block_scales = contramap::<Scales32<bf16, Out, In, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<m![Out / 32], 1, m![Out / 32 = 1 # (Out / 32), Out % 32, In / 32], _>(
                    scales.clone(),
                    block,
                ),
            );
            let held = contramap::<Scales32Vrf<Out, In, C>, { Transport::Direct(Tu::Sub) }, (), _>(
                &mut *device,
                block_scales.view(),
            );
            let dequant: Codes32<bf16, Out, In, C> = map(
                &mut *device,
                Map::<Codes32<bf16, Out, In, C>, Looked<f8e4m3, Order32<In>>>::looked(|x| {
                    x.fp(|x| x.mul(&held))
                }),
                block_codes.view(),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    dequant.view(),
                    view::tile::<
                        m![Out / 32],
                        1,
                        m![Out / 32 = 1 #{!} (Out / 32), Out % 32, In / 32, In % 32],
                        _,
                    >(restored.view_mut(), block),
                ),
            );
        }
        let restored: HbmTensor<bf16, C, m![Out, In]> = view::relabel(restored);
        linear(device, (&act, &restored, &()))
    }
}

impl<In: AxisName, Out: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![In]>,
        &Scaled<
            HbmTensor<f4e2m1, C, m![Out, In]>,
            HbmTensor<bf16, C, m![Out, In / 32]>,
            { Quantization::MXFP4 },
        >,
        &(),
    )
{
    type Output = HbmTensor<bf16, C, m![Out]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        let borrowed = Scaled::<_, _, { Quantization::MXFP4 }> {
            codes: &weight.codes,
            scales: &weight.scales,
            extra: (),
        };
        linear(device, (input, &borrowed, bias))
    }
}
