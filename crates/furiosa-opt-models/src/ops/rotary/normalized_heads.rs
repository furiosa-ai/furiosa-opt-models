//! RoPE for head panels already present in the norm's SRAM layout.

use super::{CoefficientRows, Half, OutputHalf, Rotary, Rotation, Row};
use crate::ops::vector::Zip;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Normalized heads remain in the norm's feature slices until rotary consumes them.
pub(crate) type NormalizedHeads<N, R, H, Chips> = DmTensor<
    bf16,
    Chips,
    crate::ops::normalization::Cluster,
    crate::ops::normalization::FeatureSlices<H>,
    m![N, R, H % ({ Symbol<crate::ops::normalization::Chunk<H>> })],
>;

/// Keep at most four slices per token. Each slice rotates whole heads.
#[derive(Clone, Debug)]
struct HeadsPerSlice<N>(PhantomData<N>);

impl<N: AxisName> AxisName for HeadsPerSlice<N> {
    const NAME: Ident = Ident::new("RotaryHeads");
    const SIZE: usize = if N::SIZE < 4 { 1 } else { N::SIZE / 4 };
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
                (Head::SIZE / 2).is_multiple_of(crate::ops::normalization::Chunk::<Head>::SIZE)
            );
        }
        type Products<N, H> = m![{ Local<N> }, OutputHalf, Half, { HalfWidth<H> }];
        type Factors<H> = m![OutputHalf, Half, { HalfWidth<H> }];
        type FactorView<H> = m![OutputHalf, Half = 1 #{!} 2, { HalfWidth<H> }];
        type Rotated<N, H> = m![{ Local<N> }, OutputHalf, { HalfWidth<H> }];
        type ProductTime<N, H> = m![{ Local<N> }, OutputHalf, Half, { HalfWidth<H> } / 8];
        type InputTime<N, H> = m![{ Local<N> }, OutputHalf, Half, { HalfWidth<H> } / 16];
        type ProductNarrow<N, H> = m![{ Local<N> }, OutputHalf, Half, { HalfWidth<H> } / 4];
        let mut values = DmTensor::<bf16, Chips, Groups<R>, Lanes<R, N>, Products<N, Head>>::new();
        // SAFETY: each norm feature slice holds a contiguous feature chunk. Splitting
        // the feature-slice axis into rotary halves keeps the physical order.
        unsafe {
            input.view().reshape::<Chips, crate::ops::normalization::Cluster,
                m![{ m![Half, { HalfWidth<Head> } / ({ Symbol<crate::ops::normalization::Chunk<Head>> })] } # 256],
                m![N, R, { HalfWidth<Head> } % ({ Symbol<crate::ops::normalization::Chunk<Head>> })]
            >()
        }.to_dm_view(&mut device.tdma, values.view_mut());
        let mut factors: DmTensor<bf16, Chips, Groups<R>, Lanes<R, N>, Factors<Head>> =
            DmTensor::new();
        let mut land = |device: &mut Device, data: &CoefficientRows<R, Head, Chips>, half| {
            // SAFETY: each coefficient row is its two output halves in order.
            let data = unsafe {
                data.view()
                    .reshape::<Chips, m![R, OutputHalf, { HalfWidth<Head> }]>()
            };
            data.to_dm_view(
                &mut device.tdma,
                factors
                    .view_mut()
                    .tile::<m![Half], 1, FactorView<Head>>(half),
            );
        };
        land(device, &rotation.low, 0);
        land(device, &rotation.high, 1);
        let factors: VrfTensor<f32, Chips, Groups<R>, Lanes<R, N>, Factors<Head>> = device
            .sub
            .begin(factors.view())
            .fetch::<m![OutputHalf, Half, { HalfWidth<Head> } / 16], m![{ HalfWidth<Head> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![OutputHalf, Half, { HalfWidth<Head> } / 8], m![{ HalfWidth<Head> } % 8]>()
            .to_vrf();
        // The scalar H3 path rounds each product to BF16 before adding the two products.
        let products: DmTensor<bf16, Chips, Groups<R>, Lanes<R, N>, Products<N, Head>> = device
            .main
            .begin(values.view())
            .fetch::<InputTime<N, Head>, m![{ HalfWidth<Head> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<ProductTime<N, Head>, m![{ HalfWidth<Head> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<ProductNarrow<N, Head>, m![{ HalfWidth<Head> } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &factors)
            .vector_widen_concat::<ProductTime<N, Head>, m![{ HalfWidth<Head> } % 8]>()
            .vector_final()
            .cast::<bf16, m![{ HalfWidth<Head> } % 8 # 16]>()
            .commit_trim::<m![{ HalfWidth<Head> } % 8]>()
            .commit();
        let output: DmTensor<bf16, Chips, Groups<R>, Lanes<R, N>, Rotated<N, Head>> = device
            .main
            .begin(products.view())
            .fetch::<InputTime<N, Head>, m![{ HalfWidth<Head> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<ProductTime<N, Head>, m![{ HalfWidth<Head> } % 8]>()
            .vector_init()
            .vector_zip::<
                Half,
                m![{ Local<N> }, OutputHalf, { HalfWidth<Head> } / 8],
                m![{ Local<N> }, OutputHalf, { HalfWidth<Head> } / 4],
                m![{ HalfWidth<Head> } % 4],
            >(FpBinaryOp::AddF)
            .vector_final()
            .cast::<bf16, m![{ HalfWidth<Head> } % 8 # 16]>()
            .commit_trim::<m![{ HalfWidth<Head> } % 8]>()
            .commit();
        // SAFETY: the two output halves have the same in-slice order as a full head.
        let output =
            unsafe { output.reshape::<Chips, Groups<R>, Lanes<R, N>, m![{ Local<N> }, Head]>() };
        output.to_hbm(&mut device.tdma)
    }
}
