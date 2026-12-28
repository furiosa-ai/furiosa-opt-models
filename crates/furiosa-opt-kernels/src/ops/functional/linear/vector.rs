//! Vector-engine passes that several ops share, each emitting the same stages at every caller.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::functional::activation::elementwise::Add;
use crate::ops::functional::activation::elementwise::cast::Finite;
use crate::ops::primitives::fold::dot::products::Turned;
use crate::ops::primitives::method::{Main, Sub};
use crate::ops::primitives::{
    Along, Contramap, Everywhere, Fold, Interleave, Map, Monoid, Ordered, Packets, Prefix, Sink,
    ZipWith,
};

/// The smallest E4M3 row scale: a row of zeros quantizes to zeros instead of dividing by zero.
pub(crate) const SMALLEST: f32 = 1e-12;

/// A row quantization's passes in DM: `Time` packets of eight `Reduce` values, fetched as `Fetched`
/// and split as `Narrow`; each of `Rows` takes its largest scale over `Slices`.
pub(crate) struct Quantization<Time, Narrow, Reduce, Rows, Slices, Outer, Inner, Fetched = Time>(
    PhantomData<(Time, Narrow, Reduce, Rows, Slices, Outer, Inner, Fetched)>,
);

impl<Time: M, Narrow: M, Reduce: AxisName, Rows: M, Slices: M, Outer: M, Inner: M, Fetched: M>
    Quantization<Time, Narrow, Reduce, Rows, Slices, Outer, Inner, Fetched>
{
    /// The token-dynamic FP8 scale, retained in FP32 through quantization and contraction.
    /// Source: <https://github.com/vllm-project/vllm/blob/dc1b4a6f1300003ae27f033afbdff5e2683721ce/csrc/quantization/fp8/common.cuh>.
    pub(crate) fn scales_f32<
        'l,
        D: MaterializableScalar + FetchCast<f32>,
        X: M,
        C: M,
        S: M,
        E: M,
        Out,
    >(
        device: &mut Device,
        input: DmTensorView<'l, D, X, C, S, E>,
        sink: Out,
    ) -> Out::Output
    where
        Out: Sink<{ Tu::Main }, f32, X, C, Slices, m![1]>,
    {
        Fold::<
            { Monoid::Max },
            DmTensor<f32, X, C, Slices, m![1]>,
            Along<
                Reduce,
                Packets<Fetched, m![Reduce % 8]>,
                Rows,
                Turned<(), m![{ Outer }, { Inner } / 2], m![{ Inner } % 2]>,
                Everywhere,
            >,
        >::on(
            Main,
            |x| x.abs().narrow(),
            |max| max.div(448.0_f32).pad().max(1.0_f32 / (448.0 * 512.0)),
        )
        .forward(device, (input, sink))
    }

    /// Each row's scale of `input`, stored into `sink`.
    pub(crate) fn scales<
        'l,
        D: MaterializableScalar + FetchCast<f32>,
        X: M,
        C: M,
        S: M,
        E: M,
        Out,
    >(
        device: &mut Device,
        input: DmTensorView<'l, D, X, C, S, E>,
        sink: Out,
    ) -> Out::Output
    where
        Out: Sink<{ Tu::Main }, bf16, X, C, Slices, m![1]>,
    {
        Fold::<
            { Monoid::Max },
            DmTensor<bf16, X, C, Slices, m![1]>,
            Along<
                Reduce,
                Packets<Fetched, m![Reduce % 8]>,
                Rows,
                Turned<(), Outer, Inner>,
                Everywhere,
            >,
        >::on(
            Main,
            |x| x.narrow().magnitude(),
            |max| max.div(<f8e4m3 as Finite>::LARGEST).pad().max(SMALLEST),
        )
        .forward(device, (input, sink))
    }

    /// The rows of `input` over their `scale` in E4M3, stored into `sink`.
    pub(crate) fn rows<'l, D, X: M, C: M, S: M, E: M, Scale: M, Out>(
        device: &mut Device,
        input: DmTensorView<'l, D, X, C, S, E>,
        scale: &VrfTensor<f32, X, C, S, Scale>,
        sink: Out,
    ) -> Out::Output
    where
        D: MaterializableScalar + FetchCast<f32>,
        Out: Sink<{ Tu::Main }, f8e4m3, X, C, S, m![1]>,
    {
        Map::<
            DmTensor<f8e4m3, X, C, S, m![1]>,
            Packets<Time, m![Reduce % 8], m![Reduce % 8], Fetched, m![Reduce % 8]>,
        >::on(Main, |x| x.narrow().div(scale).widen())
        .forward(device, (input, sink))
    }
}

impl Add {
    /// `left + right` in FP32, rounded once to BF16, the terms read interleaved along `Inputs` in
    /// `Time` packets of `Run` runs of `Packet` values, stored into `sink`.
    pub(crate) fn of<
        'l,
        Time: M,
        Run: M,
        Packet: M,
        Inputs: AxisName,
        Chip: M,
        Cluster: M,
        Slice: M,
        Element: M,
        Out,
    >(
        device: &mut Device,
        (left, right): (
            &'l DmTensor<bf16, Chip, Cluster, Slice, Element>,
            &'l DmTensor<bf16, Chip, Cluster, Slice, Element>,
        ),
        sink: Out,
    ) -> Out::Output
    where
        Out: Sink<{ Tu::Main }, bf16, Chip, Cluster, Slice, Element>,
    {
        ZipWith::<DmTensor<bf16, Chip, Cluster, Slice, Element>, Interleave<Time, Run>>::eights(
            Main,
            |pair, ()| pair.zip_add(),
        )
        .forward(device, (left.view(), right.view(), (), sink))
    }
}

/// Agree token scales when the two clusters own disjoint input features of the same rows.
/// The input already contains a maximum over each cluster's complete input half. Only scale
/// metadata crosses clusters; activations retain their contraction ownership.
pub(crate) fn cluster_max<X: M, C: M, S: M, R: M>(
    device: &mut Device,
    local: &DmTensor<f32, X, C, S, R>,
    rows: usize,
) -> DmTensor<f32, X, C, S, R> {
    const {
        assert!(C::SIZE == 2 && R::SIZE.is_multiple_of(8));
    }
    let remote: DmTensor<f32, X, C, S, R> = local.view().cluster_swap().to_dm(&mut device.tdma);
    let other: VrfTensor<f32, X, C, S, R> = Contramap::<
        VrfTensor<_, _, _, _, _>,
        Ordered<Packets<m![{ R } / 8], m![{ R } % 8]>, Sub>,
    >::new()
    .forward(device, remote.view());
    let mut output = DmTensor::new();
    Map::<DmTensor<f32, X, C, S, R>, Packets<m![{ R } / 8], m![{ R } % 8]>>::on(Main, |x| {
        x.max(&other)
    })
    .forward(
        device,
        (
            local.view(),
            output.view_mut(),
            Prefix::<m![{ R } / 8]>::new(rows.div_ceil(8)),
        ),
    );
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Rows = 8, Hidden = 4096];
    type Q = Quantization<
        m![Rows, Hidden % 64 / 8],
        m![Rows, Hidden % 64 / 4],
        Hidden,
        m![Rows],
        m![4, 1 # 64],
        m![Rows / 8],
        m![Rows % 8],
    >;

    #[device(chip = 1)]
    fn token_quantized(
        device: &mut Device,
        input: &HbmTensor<bf16, m![1], m![Rows, Hidden]>,
    ) -> (
        HbmTensor<f8e4m3, m![1], m![Rows, Hidden]>,
        HbmTensor<f32, m![1], m![Hidden / 64, Rows]>,
    ) {
        let input: DmTensor<bf16, m![1], m![2], m![4, Hidden / 64], m![Rows, Hidden % 64]> =
            input.to_dm(&mut device.tdma);
        let mut scales: DmTensor<f32, m![1], m![2], m![4, 1 # 64], m![Rows]> = DmTensor::new();
        Q::scales_f32(device, input.view(), scales.view_mut());
        // SAFETY: the maximum reduction broadcasts each row's scale to all 64 feature slices.
        let copies = unsafe {
            scales
                .view()
                .reshape::<m![1], m![2], m![4, Hidden / 64], m![Rows]>()
        };
        let factors: VrfTensor<f32, m![1], m![2], m![4, Hidden / 64], m![Rows]> = Contramap::<
            VrfTensor<_, _, _, _, _>,
            Ordered<Packets<m![Rows / 8], m![Rows % 8]>, Sub>,
        >::new()
        .forward(device, copies.clone());
        let mut codes: DmTensor<f8e4m3, m![1], m![2], m![4, Hidden / 64], m![Rows, Hidden % 64]> =
            DmTensor::new();
        Q::rows(device, input.view(), &factors, codes.view_mut());
        let mut stored = HbmTensor::new();
        copies.to_hbm_view(&mut device.tdma, stored.view_mut());
        (codes.to_hbm(&mut device.tdma), stored)
    }

    /// Each token uses its complete input's FP32 scale, including zero/tiny rows and a largest
    /// magnitude in the final feature slice; FP8 codes follow true division at that scale.
    #[tokio::test(flavor = "current_thread")]
    async fn token_scales_preserve_fp32_and_the_floor() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(token_quantized.topology());
        let magnitudes = [0.0, 1e-8, 0.001, 1.25, 7.5, 33.0, 448.0, 1e30];
        let input: Vec<_> = (0..Rows::SIZE * Hidden::SIZE)
            .map(|at| {
                let (row, feature) = (at / Hidden::SIZE, at % Hidden::SIZE);
                bf16::from_f32(
                    magnitudes[row]
                        * if feature == Hidden::SIZE - 1 {
                            -1.0
                        } else {
                            ((feature % 97) as f32 - 48.0) / 64.0
                        },
                )
            })
            .collect();
        let source = HostTensor::<bf16, m![Rows, Hidden]>::from_vec(input.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let (codes, scales) = launch(token_quantized, (&mut device, &source))
            .await
            .unwrap();
        let codes = codes
            .to_host::<m![Rows, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let scales = scales
            .to_host::<m![Hidden / 64, Rows]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for row in 0..Rows::SIZE {
            let values = &input[row * Hidden::SIZE..(row + 1) * Hidden::SIZE];
            let maximum = values
                .iter()
                .map(|v| v.to_f32().abs())
                .fold(0.0_f32, f32::max);
            let scale = (maximum / 448.0).max(1.0 / (448.0 * 512.0));
            for slice in 0..64 {
                assert_eq!(
                    scales[slice * Rows::SIZE + row].to_bits(),
                    scale.to_bits(),
                    "row {row}, slice {slice}"
                );
            }
            for (column, value) in values.iter().enumerate() {
                let expected = f8e4m3::from_f32(value.to_f32() / scale);
                assert_eq!(
                    codes[row * Hidden::SIZE + column].to_f32(),
                    expected.to_f32(),
                    "row {row}, column {column}"
                );
            }
        }
    }
}
