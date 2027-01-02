//! Microscaling FP8 (`1x32` UE8M0) and FP4 (`1x32` UE8M0, `1x16` E4M3) activation quantizers.

use crate::functional::quantization::Quantize;
use crate::primitives::order::{Dense, Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::tag::{self, Guard};
use crate::primitives::{Map, Reduce, Transport, ZipWith, contramap, map, reduce, zip_with};
use crate::tensor::layout::BroadcastClusters as Cluster;
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::{prelude::*, scalar::Finite, view};
use core::marker::PhantomData;

axes![Block32 = 32, Block16 = 16];

#[derive(Clone, Debug)]
struct Groups<K, const G: usize>(PhantomData<K>);

impl<K: AxisName, const G: usize> AxisName for Groups<K, G> {
    const NAME: Ident = Ident::new("Groups");
    const SIZE: usize = K::SIZE / G;
}

/// Exact IEEE-754 FP32 power-of-two ceiling for positive normal floats:
/// `2^ceil(log2(x)) = f32::from_bits((x.to_bits() + 0x007f_ffff) & 0xff80_0000)`.
const MANTISSA_MASK: i32 = 0x007f_ffff;
const EXPONENT_MASK: i32 = -0x0080_0000;
const FP8_AMAX_FLOOR: f32 = 1e-4;
const FP4_E4M3_FLOOR: f32 = 6.0 / 512.0;
const FP4_E8M0_FLOOR: f32 = 6.0 * f32::MIN_POSITIVE;
const ROUND: [f32; 3] = [
    1.5 * (1 << 22) as f32,
    1.5 * (1 << 23) as f32,
    1.5 * (1 << 24) as f32,
];

type G32<K> = Symbol<Groups<K, 32>>;
type G16<K> = Symbol<Groups<K, 16>>;

type Group32<D, R, K, C> = DmTensor<D, C, Cluster, m![R # 256], m![{ G32<K> }, Block32]>;
type Scale32<D, R, K, C> = DmTensor<D, C, Cluster, m![R # 256], m![{ G32<K> }]>;
type Scale32Order<K> = Packets<m![({ G32<K> }) / 8], m![({ G32<K> }) % 8]>;
type Scale32Vrf<R, K, C> = VrfTensor<f32, C, Cluster, m![R # 256], m![{ G32<K> }]>;
type Order32<K> = Packets<
    m![{ G32<K> }, Block32 / 8],
    m![Block32 % 8],
    m![Block32 % 8],
    m![{ G32<K> }],
    m![Block32],
>;

type Group16<D, R, K, C> = DmTensor<D, C, Cluster, m![R # 256], m![{ G16<K> }, Block16]>;
type Scale16<D, R, K, C> = DmTensor<D, C, Cluster, m![R # 256], m![{ G16<K> }]>;
type Scale16Vrf<R, K, C> = VrfTensor<f32, C, Cluster, m![R # 256], m![{ G16<K> }]>;
type Order16<K> = Packets<
    m![{ G16<K> }, Block16 / 8],
    m![Block16 % 8],
    m![Block16 % 8],
    m![{ G16<K> }],
    m![Block16],
>;

/// Quantizes BF16 `[R, K]` rows into `1x32` UE8M0 FP8 codes and FP32 power-of-two scales.
impl<R: AxisName, K: AxisName, C: M>
    Quantize<
        Scaled<
            HbmTensor<f8e4m3, C, m![R, K]>,
            HbmTensor<f32, C, m![R, K / 32]>,
            { Quantization::MXFP8 },
        >,
    > for &HbmTensor<bf16, C, m![R, K]>
{
    #[inline(always)]
    fn forward(
        self,
        device: &mut Device,
    ) -> Scaled<
        HbmTensor<f8e4m3, C, m![R, K]>,
        HbmTensor<f32, C, m![R, K / 32]>,
        { Quantization::MXFP8 },
    > {
        const {
            assert!(R::SIZE <= 256 && K::SIZE > 0 && K::SIZE.is_multiple_of(32));
        };
        let rows = contramap::<Group32<bf16, R, K, C>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<HbmTensorView<_, C, m![R, { G32<K> }, Block32]>, _>(self.view()),
        );
        let raw: Scale32<f32, R, K, C> = reduce(
            &mut *device,
            Reduce::<
                { ReduceOp::Max },
                Scale32<f32, R, K, C>,
                Along<Block32, Order32<K>, m![{ G32<K> }], Dense>,
            >::on(
                |x| x.abs().fours(),
                |largest| {
                    largest
                        .div(f8e4m3::LARGEST)
                        .pad()
                        .max(const { FP8_AMAX_FLOOR / f8e4m3::LARGEST })
                },
            ),
            rows.view(),
        );
        let added: Scale32<f32, R, K, C> = map(
            &mut *device,
            Map::<Scale32<f32, R, K, C>, Scale32Order<K>>::on(|x| {
                x.bits().add(MANTISSA_MASK).floats()
            }),
            raw.view(),
        );
        let scales: Scale32<f32, R, K, C> = map(
            &mut *device,
            Map::<Scale32<f32, R, K, C>, Scale32Order<K>>::on(|x| {
                x.bits().and(EXPONENT_MASK).floats()
            }),
            added.view(),
        );
        let held = contramap::<Scale32Vrf<R, K, C>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            scales.view(),
        );
        let codes: Group32<f8e4m3, R, K, C> = map(
            &mut *device,
            Map::<Group32<f8e4m3, R, K, C>, Order32<K>>::on(|x| {
                x.fp(|x| x.div(&held))
                    .max(-f8e4m3::LARGEST)
                    .min(f8e4m3::LARGEST)
            }),
            rows.view(),
        );
        let codes = contramap::<
            HbmTensor<f8e4m3, C, m![R, { G32<K> }, Block32]>,
            { Transport::Tdma },
            (),
            _,
        >(&mut *device, &codes);
        let scales = contramap::<HbmTensor<f32, C, m![R, { G32<K> }]>, { Transport::Tdma }, (), _>(
            device, &scales,
        );
        Scaled {
            codes: view::relabel(codes),
            scales: view::relabel(scales),
            extra: (),
        }
    }
}

/// Fused `1x32` UE8M0 FP8 quantize + dequantize back to BF16 (used by sliding-window KV and `wo_a`).
impl<R: AxisName, K: AxisName, C: M> Quantize<HbmTensor<bf16, C, m![R, K]>>
    for (&HbmTensor<bf16, C, m![R, K]>, [(); 32])
{
    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<bf16, C, m![R, K]> {
        let (input, _) = self;
        let Scaled { codes, scales, .. } = Quantize::<
            Scaled<
                HbmTensor<f8e4m3, C, m![R, K]>,
                HbmTensor<f32, C, m![R, K / 32]>,
                { Quantization::MXFP8 },
            >,
        >::forward(input, &mut *device);
        let codes = contramap::<Group32<f8e4m3, R, K, C>, { Transport::Tdma }, (), _>(
            &mut *device,
            view::relabel::<HbmTensorView<_, C, m![R, { G32<K> }, Block32]>, _>(codes.view()),
        );
        let scales = contramap::<Scale32<f32, R, K, C>, { Transport::Tdma }, (), _>(
            &mut *device,
            view::relabel::<HbmTensorView<_, C, m![R, { G32<K> }]>, _>(scales.view()),
        );
        let held = contramap::<Scale32Vrf<R, K, C>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            scales.view(),
        );
        let out: Group32<bf16, R, K, C> = map(
            &mut *device,
            Map::<Group32<bf16, R, K, C>, Order32<K>>::on(|x| x.fp(|x| x.mul(&held))),
            codes.view(),
        );
        let out = contramap::<
            HbmTensor<bf16, C, m![R, { G32<K> }, Block32]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &out);
        view::relabel(out)
    }
}

/// Fused `1x16` E4M3 FP4 E2M1 quantize + dequantize back to BF16 (used by CSA2 compressed KV).
impl<R: AxisName, K: AxisName, C: M> Quantize<HbmTensor<bf16, C, m![R, K]>>
    for (&HbmTensor<bf16, C, m![R, K]>, [(); 16])
{
    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<bf16, C, m![R, K]> {
        const {
            assert!(R::SIZE <= 256 && K::SIZE > 0 && K::SIZE.is_multiple_of(16));
        };
        let (input, _) = self;
        let rows = contramap::<Group16<bf16, R, K, C>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<HbmTensorView<_, C, m![R, { G16<K> }, Block16]>, _>(input.view()),
        );
        let scale_fp8: Scale16<f8e4m3, R, K, C> = reduce(
            &mut *device,
            Reduce::<
                { ReduceOp::Max },
                Scale16<f8e4m3, R, K, C>,
                Along<Block16, Order16<K>, m![{ G16<K> }], Dense>,
            >::on(
                |x| x.abs().fours(),
                |largest| {
                    largest
                        .div(f4e2m1::LARGEST)
                        .pad()
                        .max(const { FP4_E4M3_FLOOR / f4e2m1::LARGEST })
                        .min(f8e4m3::LARGEST)
                },
            ),
            rows.view(),
        );
        let held = contramap::<Scale16Vrf<R, K, C>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            scale_fp8.view(),
        );
        let scaled: Group16<f32, R, K, C> = map(
            &mut *device,
            Map::<Group16<f32, R, K, C>, Order16<K>>::on(|x| {
                x.fp(|x| x.div(&held))
                    .max(-f4e2m1::LARGEST)
                    .min(f4e2m1::LARGEST)
            }),
            rows.view(),
        );
        let below = Guard::both_set(0, 1);
        let within = Guard::both_set(2, 3);
        let rounded: Group16<f32, R, K, C> = zip_with(
            &mut *device,
            ZipWith::<Group16<f32, R, K, C>>::eights(|x, (below, within)| {
                x.compared([
                    Cmp::Less(2.0f32),
                    Cmp::Greater(-2.0f32),
                    Cmp::Less(4.0f32),
                    Cmp::Greater(-4.0f32),
                ])
                .fp(|x| {
                    x.add(
                        tag::two_imm((below, ROUND[0]), (within, ROUND[1]))
                            .imm(Guard::all().into(), ROUND[2]),
                    )
                })
                .plus(
                    tag::two_imm((below, -ROUND[0]), (within, -ROUND[1]))
                        .imm(Guard::all().into(), -ROUND[2]),
                )
            }),
            (scaled.view(), (below, within)),
        );
        let out: Group16<bf16, R, K, C> = map(
            &mut *device,
            Map::<Group16<bf16, R, K, C>, Order16<K>>::on(|x| x.fp(|x| x.mul(&held))),
            rounded.view(),
        );
        let out = contramap::<
            HbmTensor<bf16, C, m![R, { G16<K> }, Block16]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &out);
        view::relabel(out)
    }
}

/// Fused `1x32` UE8M0 FP4 E2M1 quantize + dequantize back to BF16 (used by CSA2 indexer Q/K).
impl<R: AxisName, K: AxisName, C: M> Quantize<HbmTensor<bf16, C, m![R, K]>>
    for (&HbmTensor<bf16, C, m![R, K]>, [(); 4])
{
    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<bf16, C, m![R, K]> {
        const {
            assert!(R::SIZE <= 256 && K::SIZE > 0 && K::SIZE.is_multiple_of(32));
        };
        let (input, _) = self;
        let rows = contramap::<Group32<bf16, R, K, C>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<HbmTensorView<_, C, m![R, { G32<K> }, Block32]>, _>(input.view()),
        );
        let raw: Scale32<f32, R, K, C> = reduce(
            &mut *device,
            Reduce::<
                { ReduceOp::Max },
                Scale32<f32, R, K, C>,
                Along<Block32, Order32<K>, m![{ G32<K> }], Dense>,
            >::on(
                |x| x.abs().fours(),
                |largest| {
                    largest
                        .div(f4e2m1::LARGEST)
                        .pad()
                        .max(const { FP4_E8M0_FLOOR / f4e2m1::LARGEST })
                },
            ),
            rows.view(),
        );
        let added: Scale32<f32, R, K, C> = map(
            &mut *device,
            Map::<Scale32<f32, R, K, C>, Scale32Order<K>>::on(|x| {
                x.bits().add(MANTISSA_MASK).floats()
            }),
            raw.view(),
        );
        let scales: Scale32<f32, R, K, C> = map(
            &mut *device,
            Map::<Scale32<f32, R, K, C>, Scale32Order<K>>::on(|x| {
                x.bits().and(EXPONENT_MASK).floats()
            }),
            added.view(),
        );
        let held = contramap::<Scale32Vrf<R, K, C>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            scales.view(),
        );
        let scaled: Group32<f32, R, K, C> = map(
            &mut *device,
            Map::<Group32<f32, R, K, C>, Order32<K>>::on(|x| {
                x.fp(|x| x.div(&held))
                    .max(-f4e2m1::LARGEST)
                    .min(f4e2m1::LARGEST)
            }),
            rows.view(),
        );
        let below = Guard::both_set(0, 1);
        let within = Guard::both_set(2, 3);
        let rounded: Group32<f32, R, K, C> = zip_with(
            &mut *device,
            ZipWith::<Group32<f32, R, K, C>>::eights(|x, (below, within)| {
                x.compared([
                    Cmp::Less(2.0f32),
                    Cmp::Greater(-2.0f32),
                    Cmp::Less(4.0f32),
                    Cmp::Greater(-4.0f32),
                ])
                .fp(|x| {
                    x.add(
                        tag::two_imm((below, ROUND[0]), (within, ROUND[1]))
                            .imm(Guard::all().into(), ROUND[2]),
                    )
                })
                .plus(
                    tag::two_imm((below, -ROUND[0]), (within, -ROUND[1]))
                        .imm(Guard::all().into(), -ROUND[2]),
                )
            }),
            (scaled.view(), (below, within)),
        );
        let out: Group32<bf16, R, K, C> = map(
            &mut *device,
            Map::<Group32<bf16, R, K, C>, Order32<K>>::on(|x| x.fp(|x| x.mul(&held))),
            rounded.view(),
        );
        let out = contramap::<
            HbmTensor<bf16, C, m![R, { G32<K> }, Block32]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &out);
        view::relabel(out)
    }
}
