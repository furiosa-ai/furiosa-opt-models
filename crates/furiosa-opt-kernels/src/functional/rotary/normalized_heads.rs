//! RoPE for head panels already present in the norm's SRAM layout.

use super::{CoefficientRows, Half, OutputHalf, Rotary, Rotation, Row};
use crate::Module;
use crate::functional::linear::panels;
use crate::functional::normalization::Spread;
use crate::functional::normalization::panels::{
    DeferredHeadNorm, ProjectedHeads, blocked_heads, row_heads,
};

use crate::primitives::hardware::ve::Packets;
use crate::primitives::zip_with::Unzip;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::live::Live;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Normalized heads remain in the norm's feature slices until rotary consumes them.
pub(crate) type NormalizedHeads<N, R, H, Chips> = DmTensor<
    bf16,
    Chips,
    crate::functional::normalization::Cluster,
    crate::functional::normalization::FeatureSlices<H>,
    m![N, R, H % ({ Symbol<crate::functional::normalization::Chunk<H>> })],
>;

/// Keep at most four slices per token. Each slice rotates whole heads.
#[derive(Clone, Debug)]
struct HeadsPerSlice<N>(PhantomData<N>);

impl<N: AxisName> AxisName for HeadsPerSlice<N> {
    const NAME: Ident = Ident::new("RotaryHeads");
    const SIZE: usize = {
        assert!(N::SIZE > 0 && (N::SIZE <= 4 || N::SIZE.is_multiple_of(4)));
        if N::SIZE <= 4 { 1 } else { N::SIZE / 4 }
    };
}

impl<Head: AxisName, Chips: M> Rotary<Head, Head, bf16, Chips> {
    /// Rotate one panel of already normalized heads without round-tripping through HBM.
    pub(crate) fn rotate_normalized_heads<N: AxisName, R: AxisName>(
        &self,
        device: &mut Device,
        input: &NormalizedHeads<N, R, Head, Chips>,
        rotation: &Rotation<Head, Chips, R>,
    ) -> HbmTensor<bf16, Chips, m![R, N, Head]>
    where
        Chips: 'static,
    {
        type Groups<R> = m![R / (R / 2)];
        type Lanes<R, N> = m![R % (R / 2), N / ({ Symbol<HeadsPerSlice<N>> }) # 4];
        type Local<N> = m![N % ({ Symbol<HeadsPerSlice<N>> })];
        type HalfWidth<H> = Symbol<Row<H>>;
        const {
            assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(2) && R::SIZE / 2 * 4 <= 256);
            assert!(
                (Head::SIZE / 2)
                    .is_multiple_of(crate::functional::normalization::Chunk::<Head>::SIZE)
            );
        }
        type Products<N, H> = m![{ Local<N> }, OutputHalf, Half, { HalfWidth<H> }];
        type Factors<H> = m![OutputHalf, Half, { HalfWidth<H> }];
        type FactorView<H> = m![OutputHalf, Half = 1 #{!} 2, { HalfWidth<H> }];
        type Rotated<N, H> = m![{ Local<N> }, OutputHalf, { HalfWidth<H> }];
        let mut values = DmTensor::<bf16, Chips, Groups<R>, Lanes<R, N>, Products<N, Head>>::new();
        // SAFETY: each norm feature slice holds a contiguous feature chunk. Splitting
        // the feature-slice axis into rotary halves keeps the physical order.
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                unsafe {
                    input.view().reshape::<
                    Chips,
                    crate::functional::normalization::Cluster,
                    m![{ m![Half, { HalfWidth<Head> } / ({ Symbol<crate::functional::normalization::Chunk<Head>> })] } # 256],
                    m![N, R, { HalfWidth<Head> } % ({ Symbol<crate::functional::normalization::Chunk<Head>> })],
                >()
                },
                values.view_mut(),
            ),
        );
        let mut factors: DmTensor<bf16, Chips, Groups<R>, Lanes<R, N>, Factors<Head>> =
            DmTensor::new();
        let mut land = |device: &mut Device, data: &CoefficientRows<R, Head, Chips>, half| {
            // SAFETY: each coefficient row is its two output halves in order.
            let data = unsafe {
                data.view()
                    .reshape::<Chips, m![R, OutputHalf, { HalfWidth<Head> }]>()
            };
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    data,
                    factors
                        .view_mut()
                        .tile::<m![Half], 1, FactorView<Head>>(half),
                ),
            );
        };
        land(device, &rotation.low, 0);
        land(device, &rotation.high, 1);
        type Order<Outer, H> = Packets<
            m![{ Outer }, Half, { HalfWidth<H> } / 8],
            m![{ HalfWidth<H> } % 8],
            m![{ HalfWidth<H> } % 8],
            m![{ Outer }, Half, { HalfWidth<H> } / 16],
            m![{ HalfWidth<H> } % 16],
        >;
        let factors = contramap::<
            VrfTensor<f32, Chips, Groups<R>, Lanes<R, N>, Factors<Head>>,
            { Transport::Direct(Tu::Sub) },
            Order<m![OutputHalf], Head>,
            _,
        >(&mut *device, factors.view());
        // Round each product to BF16 before summing to match the scalar rotary contract.
        let products = map(
            &mut *device,
            Map::<
                DmTensor<bf16, Chips, Groups<R>, Lanes<R, N>, Products<N, Head>>,
                Order<m![{ Local<N> }, OutputHalf], Head>,
            >::on(|x| x.narrow().mul(&factors).widen()),
            values.view(),
        );
        let output = zip_with(
            &mut *device,
            ZipWith::<
                DmTensor<bf16, Chips, Groups<R>, Lanes<R, N>, Rotated<N, Head>>,
                Unzip<Half, m![{ Local<N> }, OutputHalf], m![{ HalfWidth<Head> } / 16], 16>,
            >::eights(|halves, ()| halves.narrow().zip_add().widen()),
            products.view(),
        );
        // SAFETY: the two output halves have the same in-slice order as a full head.
        let output =
            unsafe { output.reshape::<Chips, Groups<R>, Lanes<R, N>, m![{ Local<N> }, Head]>() };
        contramap::<HbmTensor<bf16, Chips, m![R, N, Head]>, { Transport::Tdma }, (), _>(
            device, &output,
        )
    }
}

type Table<R, Head, Chips> = (
    HbmTensor<bf16, Chips, m![R, Head]>,
    HbmTensor<bf16, Chips, m![R, Head]>,
);

/// Query and key operands must share the same prefix block count; `query` supplies it.
impl<'a, Head, QueryHeads, KvHeads, R, T, Chips, QNorm, KNorm>
    Module<(
        (
            DeferredHeadNorm<ProjectedHeads<R, QueryHeads, Head, T, Chips>, R, T, QNorm>,
            DeferredHeadNorm<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T, KNorm>,
        ),
        &'a Table<R, Head, Chips>,
    )> for Rotary<Head, Head, bf16, Chips>
where
    Head: AxisName,
    QueryHeads: AxisName,
    KvHeads: AxisName,
    R: AxisName,
    T: AxisName,
    Chips: M + 'static,
    QNorm: for<'x> Module<&'x Spread<Head, T, Chips>, Output = Spread<Head, T, Chips>>,
    KNorm: for<'x> Module<&'x Spread<Head, T, Chips>, Output = Spread<Head, T, Chips>>,
{
    type Output = (
        Live<HbmTensor<bf16, Chips, m![R, QueryHeads, Head]>, R, T>,
        Live<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T>,
    );

    fn forward(
        &self,
        device: &mut Device,
        ((query, key), table): (
            (
                DeferredHeadNorm<ProjectedHeads<R, QueryHeads, Head, T, Chips>, R, T, QNorm>,
                DeferredHeadNorm<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T, KNorm>,
            ),
            &'a Table<R, Head, Chips>,
        ),
    ) -> Self::Output {
        let work = query.work();
        let mut rotated_q = HbmTensor::<bf16, Chips, m![R, QueryHeads, Head]>::new();
        let mut rotated_k = HbmTensor::<bf16, Chips, m![R, KvHeads, Head]>::new();
        for panel in 0..work.blocks() {
            let q = blocked_heads(device, query.norm(), query.value(), panel);
            let k = row_heads(device, key.norm(), key.value(), panel);
            let rotation = Rotation {
                low: panels::read::<R, T, _, _, _>(&table.0, panel),
                high: panels::read::<R, T, _, _, _>(&table.1, panel),
            };
            let q = self.rotate_normalized_heads(device, &q, &rotation);
            let k = self.rotate_normalized_heads(device, &k, &rotation);
            panels::write_heads::<R, T, _, QueryHeads, Head>(device, &mut rotated_q, panel, &q);
            panels::write_heads::<R, T, _, KvHeads, Head>(device, &mut rotated_k, panel, &k);
        }
        (work.with(rotated_q), work.with(rotated_k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::normalization::UnitRmsNorm;
    use crate::tensor::Parameter;
    use furiosa_opt_std::runtime::launch;

    axes![Panel = 128, Heads = 4, Head = 128, Width = 512];
    type Chip = m![1];
    type Input = HbmTensor<bf16, Chip, m![Panel, Heads, Head]>;
    type Norm = UnitRmsNorm<Head>;

    #[device(chip = 1)]
    fn rotate(
        device: &mut Device,
        input: &Input,
        norm: &Norm,
        rotation: &Rotation<Head, Chip, Panel>,
    ) -> HbmTensor<bf16, Chip, m![Panel, Heads, Head]> {
        let normalized = row_heads(device, norm, input, 0);
        Rotary::<Head>::new().rotate_normalized_heads(device, &normalized, rotation)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rotates_normalized_heads_with_bf16_product_rounding() {
        let sign = |at: usize| {
            if (at * 5 + (at / 13)) % 17 < 7 {
                -1.0
            } else {
                1.0
            }
        };
        let magnitude = |at: usize| if at.is_multiple_of(2) { 1.0 } else { 2.0 };
        let low = |at: usize| bf16::from_f32(((at * 11 + at / 9) % 101) as f32 / 99.0);
        let high = |at: usize| bf16::from_f32(((at * 17 + at / 7) % 103) as f32 / -97.0);
        let mut device = crate::tests::open(rotate.topology());
        let input = HostTensor::<bf16, m![Panel, Heads, Head]>::from_vec(
            (0..Panel::SIZE * Width::SIZE).map(|at| {
                bf16::from_f32(sign(at) * magnitude(at) * (at / Head::SIZE % 3 + 1) as f32)
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let coefficients = |value: &dyn Fn(usize) -> bf16| {
            HostTensor::<bf16, m![Panel, Head]>::from_vec((0..Panel::SIZE * Head::SIZE).map(value))
        };
        let rotation = Rotation {
            low: coefficients(&low).to_hbm(&mut device.pdma).await.unwrap(),
            high: coefficients(&high).to_hbm(&mut device.pdma).await.unwrap(),
        };
        let gain = HostTensor::<bf16, m![Head]>::from_vec(vec![bf16::from_f32(1.0); Head::SIZE])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let norm = Norm::new(Parameter::new(gain));
        let actual = launch(rotate, (&mut device, &input, &norm, &rotation))
            .await
            .unwrap()
            .to_host::<m![Panel, Heads, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        // Each head has equal numbers of magnitudes 1 and 2, scaled by an integer in 1..=3.
        let normalized = |at| {
            let gain = (at / Head::SIZE % 3 + 1) as f32;
            let epsilon = f32::from_bits(crate::functional::normalization::EPSILON as u32);
            bf16::from_f32(sign(at) * magnitude(at) * gain / (2.5 * gain * gain + epsilon).sqrt())
                .to_f32()
        };
        for (at, got) in actual.iter().enumerate() {
            let pair = at % (Head::SIZE / 2);
            let head = at / Head::SIZE * Head::SIZE;
            let coefficient = at / Width::SIZE * Head::SIZE + at % Head::SIZE;
            let a = low(coefficient).to_f32() * normalized(head + pair);
            let b = high(coefficient).to_f32() * normalized(head + pair + Head::SIZE / 2);
            let want = bf16::from_f32(bf16::from_f32(a).to_f32() + bf16::from_f32(b).to_f32());
            assert_eq!(got.to_bits(), want.to_bits(), "cell {at}");
        }
    }
}
