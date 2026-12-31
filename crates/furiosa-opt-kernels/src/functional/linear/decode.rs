//! The weight forms a contraction reads as BF16 tiles: each decodes its stored coefficients and
//! scales into the BF16 values the contraction multiplies.

use super::kernel::Tiling;
use super::sharded::Sharded;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::hardware::ve;
use crate::primitives::order::{Lanes as _, Looked, Packets};
use crate::primitives::stage;
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::quantization::{
    Activations, GroupScales, Quantization, ScalePoint, Scaled, TensorScale,
};
use crate::tensor::{Chip, dm, memory::Memory, prelude::*, view};
use core::borrow::Borrow;
use core::marker::PhantomData;

/// A weight form a contraction reads as BF16 tiles: BF16 as stored, E4M3 restored by its row's FP32
/// scale, or E2M1 restored by its E4M3 block scales under an early tensor scale.
pub(crate) trait Matrix {
    type Chips: M;
    type In: AxisName;
    type Out: AxisName;

    /// Tile `at` of tiling `T`, in BF16.
    fn tile<T: Tiling<Self::In, Self::Out>>(
        &self,
        device: &mut Device,
        at: usize,
    ) -> DmTensor<bf16, Self::Chips, T::Cluster, T::Slices, m![{ T::Rows }, { T::Inputs }]>;
}

/// A borrowed weight form reads as the form it borrows.
impl<T: Matrix> Matrix for &T {
    type Chips = T::Chips;
    type In = T::In;
    type Out = T::Out;

    fn tile<S: Tiling<Self::In, Self::Out>>(
        &self,
        device: &mut Device,
        at: usize,
    ) -> DmTensor<bf16, T::Chips, S::Cluster, S::Slices, m![{ S::Rows }, { S::Inputs }]> {
        (**self).tile::<S>(device, at)
    }
}

impl<In: AxisName, Out: AxisName, X: M> Matrix for HbmTensor<bf16, X, m![Out, In]> {
    type Chips = X;
    type In = In;
    type Out = Out;

    fn tile<T: Tiling<In, Out>>(
        &self,
        device: &mut Device,
        at: usize,
    ) -> DmTensor<bf16, X, T::Cluster, T::Slices, m![{ T::Rows }, { T::Inputs }]> {
        T::stage(device, self, at)
    }
}

impl<In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M + 'static, X: Memory> Matrix
    for Sharded<In, Out, WI, WO, C, X>
where
    X::Tensor<bf16, C, m![Out, In]>: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
{
    type Chips = C;
    type In = In;
    type Out = Out;

    fn tile<S: Tiling<In, Out>>(
        &self,
        device: &mut Device,
        at: usize,
    ) -> DmTensor<bf16, C, S::Cluster, S::Slices, m![{ S::Rows }, { S::Inputs }]> {
        self.tensor().tile::<S>(device, at)
    }
}

/// E4M3 coefficients in [output, input] order with one FP32 scale per output row.
impl<In: AxisName, Out: AxisName> Matrix
    for Scaled<
        HbmTensor<f8e4m3, Chip, m![Out, In]>,
        HbmTensor<f32, Chip, m![Out, 1 # 8]>,
        { Quantization::Fp8Channel },
    >
{
    type Chips = m![1];
    type In = In;
    type Out = Out;

    /// `bf16(coefficient * scale)` with the FP32 scale of the coefficient's output row.
    fn tile<T: Tiling<In, Out>>(
        &self,
        device: &mut Device,
        at: usize,
    ) -> DmTensor<bf16, m![1], T::Cluster, T::Slices, m![{ T::Rows }, { T::Inputs }]> {
        type Selected<R> = m![{ R } = 1 # ({ R })];
        type SelectedMut<R> = m![{ R } = 1 #{!} ({ R })];
        let coded: DmTensor<f8e4m3, m![1], T::Cluster, T::Slices, m![{ T::Rows }, { T::Inputs }]> =
            T::stage(device, &self.codes, at);
        let scales: DmTensor<f32, m![1], T::Cluster, T::Slices, m![{ T::Rows }, 1 # 8]> =
            T::stage(device, &self.scales, at);
        let mut restored = dm();
        for part in 0..<T::Restorations as M>::SIZE {
            let decoded: DmTensor<
                bf16,
                m![1],
                T::Cluster,
                T::Slices,
                m![{ T::Restored }, { T::Inputs }],
            > =
                map(
                    &mut *device,
                    Map::<
                        _,
                        Looked<bf16, Packets<m![{ T::Restored }, { T::Inputs } / 16], m![In % 16]>>,
                    >::codes(),
                    view::tile::<
                        T::Restorations,
                        1,
                        m![ { Selected<T::Restorations> }, { T::Restored }, { T::Inputs } ],
                        _,
                    >(coded.view(), part),
                );
            let scale: VrfTensor<f32, m![1], T::Cluster, T::Slices, m![{ T::Restored }, 1 # 8]> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    view::tile::<
                        T::Restorations,
                        1,
                        m![ { Selected<T::Restorations> }, { T::Restored }, 1 # 8 ],
                        _,
                    >(scales.view(), part),
                );
            map(
                &mut *device,
                Map::<
                    DmTensor<bf16, _, _, _, m![1]>,
                    Packets<
                        m![{ T::Restored }, { T::Inputs } / 8],
                        m![In % 8],
                        m![In % 8],
                        m![{ T::Restored }, { T::Inputs } / 16],
                        m![In % 16],
                    >,
                >::fours(|x| x.mul(&scale)),
                (
                    decoded.view(),
                    view::tile::<
                        T::Restorations,
                        1,
                        m![ { SelectedMut<T::Restorations> }, { T::Restored }, { T::Inputs } ],
                        _,
                    >(restored.view_mut(), part),
                ),
            );
        }
        restored
    }
}

/// E2M1 coefficients whose E4M3 group scales and early tensor scale restore them for BF16 inputs.
impl<In: AxisName, Out: AxisName> Matrix
    for Scaled<
        HbmTensor<f4e2m1, Chip, m![Out, In]>,
        HbmTensor<f8e4m3, Chip, GroupScales<In, Out>>,
        { Quantization::nvfp4(Activations::Bf16, ScalePoint::Early) },
        TensorScale,
    >
{
    type Chips = m![1];
    type In = In;
    type Out = Out;

    /// `bf16(coefficient * block scale / global)`, a slice's rows in one restoration.
    fn tile<T: Tiling<In, Out>>(
        &self,
        device: &mut Device,
        at: usize,
    ) -> DmTensor<bf16, m![1], T::Cluster, T::Slices, m![{ T::Rows }, { T::Inputs }]> {
        let coded = (
            T::stage(device, &self.codes, at),
            T::stage(device, &self.scales, at),
        );
        let global = &self.extra;
        let global = contramap::<
            DmTensor<f32, m![1], T::Cluster, T::Slices, m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, global);
        let global =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                global.view(),
            );
        Self::restore::<
            _,
            _,
            _,
            _,
            m![{ T::Rows } / ({ Symbol<Height<T::Rows, T::Inputs>> })],
            m![{ T::Rows } % ({ Symbol<Height<T::Rows, T::Inputs>> })],
            _,
            _,
        >(device, coded, |values| values.div(&global))
    }
}

/// Rows of a slice's `Rows` one restoration scales: the most, up to twelve, dividing them whose block
/// scales over `Inputs` fit the vector registers.
#[derive(Clone, Debug)]
pub(super) struct Height<Rows, Inputs>(PhantomData<fn() -> (Rows, Inputs)>);

impl<Rows: M + 'static, Inputs: M + 'static> AxisName for Height<Rows, Inputs> {
    const NAME: Ident = Ident::new("Height");
    const SIZE: usize = {
        let mut rows = 12;
        while !Rows::SIZE.is_multiple_of(rows) || rows * Inputs::SIZE / 16 * 4 > VRF {
            rows -= 1;
        }
        rows
    };
}

/// A tile of E2M1 codes, `Rows` rows of `Inputs` inputs in each slice of partition `(C, S)`, and
/// the E4M3 scale of each 16 inputs of a row.
pub(super) type Coded<C, S, Rows, Inputs> = (
    DmTensor<f4e2m1, Chip, C, S, m![{ Rows }, { Inputs }]>,
    DmTensor<f8e4m3, Chip, C, S, m![{ Rows }, { Inputs } / 16]>,
);

/// A [`Coded`] tile's `Rows` rows decoded to FP32 four lanes wide, times their block scales, at
/// stage `Stage`.
type Placed<'l, I, C, S, Rows, Inputs, Stage> = ve::Stream<
    'l,
    { Tu::Main },
    Stage,
    Chip,
    C,
    S,
    m![{ m![{ Rows }, { Inputs } / 8] }, { m![I % 8] } / 4],
    m![{ m![I % 8] } % 4],
>;

impl<In: AxisName, Out: AxisName, const Q: Quantization, Extra>
    Scaled<
        HbmTensor<f4e2m1, Chip, m![Out, In]>,
        HbmTensor<f8e4m3, Chip, GroupScales<In, Out>>,
        Q,
        Extra,
    >
{
    /// A coded tile as BF16 code times block scale, through the tensor scale's `placement`: one
    /// pass over each of its `Parts`, `Part` rows whose block scales fit the vector registers.
    pub(super) fn restore<C: M, S: M, Rows: M, Inputs: M, Parts: Count, Part: M, Stage, P>(
        device: &mut Device,
        (codes, scale): Coded<C, S, Rows, Inputs>,
        placement: P,
    ) -> DmTensor<bf16, Chip, C, S, m![{ Rows }, { Inputs }]>
    where
        Stage: stage::Stage + stage::CanTransitionTo<stage::Widen>,
        P: Copy
            + for<'l> Fn(
                Placed<'l, In, C, S, Part, Inputs, stage::Fp>,
            ) -> Placed<'l, In, C, S, Part, Inputs, Stage>,
    {
        let mut restored = dm();
        #[unroll]
        for part in 0..<Parts as M>::SIZE {
            let scale: VrfTensor<f32, Chip, C, S, m![{ Part }, { Inputs } / 16]> = contramap::<
                VrfTensor<_, _, _, _, _>,
                { Transport::Direct(Tu::Sub) },
                Packets<
                    m![{ Part }, { Inputs } / 128],
                    m![In / 16 % 8],
                    m![In / 16 % 8],
                    Part,
                    m![{ Inputs } / 16],
                >,
                _,
            >(
                &mut *device,
                view::tile::<
                    Parts,
                    1,
                    m![ { Parts } = 1 # ({ Parts }), { Part }, { Inputs } / 16 ],
                    _,
                >(scale.view(), part),
            );
            map(
                &mut *device,
                Map::<
                    DmTensor<bf16, _, _, _, m![1]>,
                    Looked<
                        f8e4m3,
                        Packets<
                            m![{ Part }, { Inputs } / 8],
                            m![In % 8],
                            m![In % 8],
                            m![{ Part }, { Inputs } / 32],
                            m![In % 32],
                        >,
                    >,
                >::looked(|x| placement(x.fours().mul(&scale)).eights()),
                (
                    view::tile::<
                        Parts,
                        1,
                        m![ { Parts } = 1 # ({ Parts }), { Part }, { Inputs } ],
                        _,
                    >(codes.view(), part),
                    view::tile::<
                        Parts,
                        1,
                        m![ { Parts } = 1 #{!} ({ Parts }), { Part }, { Inputs } ],
                        _,
                    >(restored.view_mut(), part),
                ),
            );
        }
        restored
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::activation::swiglu;
    use crate::functional::attention::geometry;
    use crate::functional::normalization::tests::random;
    use crate::functional::normalization::{RowMajor, Spread};
    use crate::tensor::{layout::Sixteen, live::Live, live::tests::count, scalar::Index};
    use furiosa_opt_std::runtime::launch;
    use std::iter;

    /// Live rows of a partial launch: one whole row group and part of the next.
    const LIVE: usize = 11;

    type Coded<I, O> = Scaled<
        HbmTensor<f4e2m1, Chip, m![O, I]>,
        HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
        { Quantization::nvfp4(Activations::Bf16, ScalePoint::Early) },
        TensorScale,
    >;

    #[device(chip = 1)]
    fn early_rows<I: AxisName, O: AxisName>(
        device: &mut Device,
        affine: &Coded<I, O>,
        live: &Index,
        input: &HbmTensor<bf16, Chip, RowMajor<I, Sixteen>>,
    ) -> HbmTensor<bf16, Chip, RowMajor<O, Sixteen>> {
        let value = contramap::<Spread<I, Sixteen>, { Transport::Tdma }, (), _>(device, input);
        let output = affine.forward(&mut *device, &Live::<(), Sixteen>::read(live).with(value));
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, output.value())
    }

    /// Every live row is the FP32 sum of its products with the BF16 coefficients
    /// `bf16(code * block scale / global)`, within one BF16 rounding of the sum and the FP32 error
    /// of summing in another order.
    async fn writes_the_early_rows<I: AxisName, O: AxisName>(device: &mut Device) {
        let mut state = 0x4e5f_0e2d_u64;
        let codes: Vec<f4e2m1> = (0..O::SIZE * I::SIZE)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                f4e2m1::from_bits((state >> 40) as u8 & 0xf)
            })
            .collect();
        let scales: Vec<f8e4m3> = (0..O::SIZE * I::SIZE / 16)
            .map(|at| f8e4m3::from_f32([0.5, 0.75, 1.25, 2.0, 1.5][at * 7 % 5]))
            .collect();
        let global = 37.5f32;
        let restored: Vec<bf16> = codes
            .iter()
            .zip(scales.iter().flat_map(|&scale| iter::repeat_n(scale, 16)))
            .map(|(code, scale)| bf16::from_f32(code.to_f32() * scale.to_f32() / global))
            .collect();
        let affine = Coded::<I, O> {
            codes: HostTensor::<f4e2m1, m![O, I]>::from_vec(codes)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            scales: HostTensor::<f8e4m3, GroupScales<I, O>>::from_vec(scales)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            extra: HostTensor::<f32, m![1 # 8]>::from_vec(iter::once(global).chain([0.0; 7]))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        };
        let live = count(LIVE).to_hbm(&mut device.pdma).await.unwrap();
        let inputs = random(Sixteen::SIZE * I::SIZE, 0x0b5e_ed11);
        let input = HostTensor::<bf16, RowMajor<I, Sixteen>>::from_vec(inputs.clone())
            .to_hbm::<Chip, RowMajor<I, Sixteen>>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(early_rows, (&mut *device, &affine, &live, &input))
            .await
            .unwrap()
            .to_host::<RowMajor<O, Sixteen>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for row in 0..LIVE {
            let input = &inputs[row * I::SIZE..][..I::SIZE];
            for (column, weights) in restored.chunks_exact(I::SIZE).enumerate() {
                let (sum, magnitude) =
                    input
                        .iter()
                        .zip(weights)
                        .fold((0.0f32, 0.0f32), |(sum, magnitude), (x, w)| {
                            let term = x.to_f32() * w.to_f32();
                            (sum + term, magnitude + term.abs())
                        });
                let tolerance = sum.abs() / 128.0 + magnitude * I::SIZE as f32 * f32::EPSILON;
                let got = output[row * O::SIZE + column].to_f32();
                assert!(
                    (got - sum).abs() <= tolerance,
                    "{} -> {}, row {row} column {column}: {got} vs {sum}",
                    I::SIZE,
                    O::SIZE,
                );
            }
        }
    }

    /// The live rows of an early-scaled NVFP4 projection give the host's sums over the restored
    /// rows, into and out of a gated MLP's intermediate width.
    #[tokio::test(flavor = "current_thread")]
    async fn writes_the_early_rows_at_each_tiling() {
        let mut device = crate::tests::open(early_rows.topology());
        type Hidden = geometry::Hidden<3840>;
        type Intermediate = swiglu::Intermediate<15360>;
        writes_the_early_rows::<Hidden, Intermediate>(&mut device).await;
        writes_the_early_rows::<Intermediate, Hidden>(&mut device).await;
    }
}
