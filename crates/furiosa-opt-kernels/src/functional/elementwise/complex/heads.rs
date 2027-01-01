//! Products of heads in the slices that made them.

use super::{Coefficients, InputHalf, OutputHalf, Row, Turns};
use crate::functional::elementwise::Mul;
use crate::functional::normalization;
use crate::primitives::order::{Interleaved, Packets};
use crate::primitives::zip_with::{Interleave, Unzip};
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::{dm, prelude::*, view};
use core::marker::PhantomData;

/// Heads as their norm leaves them, a chunk of their channels a slice.
type Normalized<N, R, H, Chips> = DmTensor<
    bf16,
    Chips,
    normalization::Cluster,
    normalization::FeatureSlices<H>,
    m![N, R, H % ({ Symbol<normalization::Chunk<H>> })],
>;

type Heads<Chips, C, S, T, H, Head> = DmTensor<bf16, Chips, C, S, m![T % 8, { H }, Head]>;

/// The 128-channel heads of `tile` times its coefficients `(low, high)`, a value rounded once,
/// after its two products add.
impl<Chips: M, C: M, S: Cells, F: AxisName, T: AxisName, H: Cells, Head: AxisName> Mul
    for (
        &Heads<Chips, C, S, T, H, Head>,
        (
            &Turns<Chips, C, S, Symbol<F>, T, Head>,
            &Turns<Chips, C, S, Symbol<F>, T, Head>,
        ),
        usize,
    )
{
    type Output = Heads<Chips, C, S, T, H, Head>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (x, (low, high), tile) = self;
        const { assert!(Head::SIZE == 128, "a head is two halves of 64 channels") };
        let mut out: DmTensor<bf16, Chips, C, S, m![T % 8, { H }, OutputHalf, Head % 64]> = dm();
        let operand = |device: &mut Device,
                       turns: &Turns<Chips, C, S, Symbol<F>, T, Head>,
                       part: usize|
         -> VrfTensor<f32, Chips, C, S, m![T % 4, OutputHalf, Head % 64]> {
            let turns = view::tile::<
                m![T % 8 / 4],
                1,
                m![F = 1 # F, T % 8 / 4 = 1 # 2, T % 4, OutputHalf, Head % 64],
                _,
            >(
                view::tile::<m![F], 1, m![F = 1 # F, T % 8, OutputHalf, Head % 64], _>(
                    view::relabel::<
                        DmTensorView<_, Chips, C, S, m![F, T % 8, OutputHalf, Head % 64]>,
                        _,
                    >(turns.view()),
                    tile,
                ),
                part,
            );
            type Order<T, Head> = Packets<
                m![T % 4, OutputHalf, Head % 64 / 8],
                m![Head % 8],
                m![Head % 8],
                m![T % 4, OutputHalf, Head % 64 / 16],
                m![Head % 16],
            >;
            contramap::<
                VrfTensor<f32, Chips, C, S, m![T % 4, OutputHalf, Head % 64]>,
                { Transport::Direct(Tu::Sub) },
                Order<T, Head>,
                _,
            >(device, turns)
        };
        #[unroll]
        for part in 0..2 {
            let low = operand(device, low, part);
            let high = operand(device, high, part);
            let rows = view::tile::<
                m![T % 8 / 4],
                1,
                m![T % 8 / 4 = 1 # 2, T % 4, { H }, InputHalf, Head % 64],
                _,
            >(
                view::relabel::<
                    DmTensorView<_, Chips, C, S, m![T % 8, { H }, InputHalf, Head % 64]>,
                    _,
                >(x.view()),
                part,
            );
            type Place<T, H, Head> = m![T % 8 / 4 = 1 #{!} 2, T % 4, { H }, OutputHalf, Head % 64];
            zip_with(
                &mut *device,
                ZipWith::<
                    DmTensor<bf16, Chips, C, S, Place<T, H, Head>>,
                    Interleave<
                        m![T % 4, { H }, OutputHalf],
                        m![Head % 64 / 16],
                        16,
                        InputHalf,
                        Interleaved<OutputHalf>,
                    >,
                >::on(|halves| halves.mul(&low, ()).mul1((), &high).zip_add()),
                (
                    rows.clone(),
                    rows,
                    view::tile::<m![T % 8 / 4], 1, Place<T, H, Head>, _>(out.view_mut(), part),
                ),
            );
        }
        view::relabel(out)
    }
}

/// The heads of a launch's rows times their coefficients, each product rounded to BF16 before the
/// two add, as PyTorch rounds them.
impl<Chips: M, C: M, S: Cells, R: AxisName, H: Cells, Head: AxisName> Mul
    for (
        &Heads<Chips, C, S, R, H, Head>,
        [&Coefficients<R, Head, Chips>; 2],
    )
{
    type Output = Heads<Chips, C, S, R, H, Head>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (x, [low, high]) = self;
        const { assert!(Head::SIZE == 128, "a head is two halves of 64 channels") };
        let mut factors: DmTensor<bf16, Chips, C, S, m![R % 8, OutputHalf, InputHalf, Head % 64]> =
            dm();
        let mut land = |device: &mut Device, rows: &HbmTensor<bf16, Chips, m![R, Head]>, half| {
            let rows = view::relabel::<HbmTensorView<_, Chips, m![R, OutputHalf, Head % 64]>, _>(
                rows.view(),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows,
                    view::tile::<
                        m![InputHalf],
                        1,
                        m![R % 8, OutputHalf, InputHalf = 1 #{!} 2, Head % 64],
                        _,
                    >(factors.view_mut(), half),
                ),
            );
        };
        land(device, low, 0);
        land(device, high, 1);
        let mut out: DmTensor<bf16, Chips, C, S, m![R % 8, { H }, OutputHalf, Head % 64]> = dm();
        #[unroll]
        for part in 0..2 {
            type Order<Rows, Head> = Packets<
                m![{ Rows }, OutputHalf, InputHalf, Head % 64 / 8],
                m![Head % 8],
                m![Head % 8],
                m![{ Rows }, OutputHalf, InputHalf, Head % 64 / 16],
                m![Head % 16],
            >;
            let factors = contramap::<
                VrfTensor<f32, Chips, C, S, m![R % 4, OutputHalf, InputHalf, Head % 64]>,
                { Transport::Direct(Tu::Sub) },
                Order<m![R % 4], Head>,
                _,
            >(
                &mut *device,
                view::tile::<
                    m![R % 8 / 4],
                    1,
                    m![ R % 8 / 4 = 1 # 2, R % 4, OutputHalf, InputHalf, Head % 64 ],
                    _,
                >(factors.view(), part),
            );
            let rows = view::tile::<
                m![R % 8 / 4],
                1,
                m![R % 8 / 4 = 1 # 2, R % 4, { H }, InputHalf, Head % 64],
                _,
            >(
                view::relabel::<
                    DmTensorView<_, Chips, C, S, m![R % 8, { H }, InputHalf, Head % 64]>,
                    _,
                >(x.view()),
                part,
            );
            let products = map(
                &mut *device,
                Map::<
                    DmTensor<bf16, Chips, C, S, m![R % 4, { H }, OutputHalf, InputHalf, Head % 64]>,
                    Order<m![R % 4, { H }], Head>,
                >::fours(|x| x.mul(&factors)),
                rows,
            );
            type Place<R, H, Head> = m![R % 8 / 4 = 1 #{!} 2, R % 4, { H }, OutputHalf, Head % 64];
            zip_with(
                &mut *device,
                ZipWith::<
                    DmTensor<bf16, Chips, C, S, Place<R, H, Head>>,
                    Unzip<InputHalf, m![R % 4, { H }, OutputHalf], m![Head % 64 / 16], 16>,
                >::on(|halves| halves.zip_add()),
                (
                    products.view(),
                    view::tile::<m![R % 8 / 4], 1, Place<R, H, Head>, _>(out.view_mut(), part),
                ),
            );
        }
        view::relabel(out)
    }
}

/// Keep at most four slices per token. Each slice rotates whole heads.
#[derive(Clone, Debug)]
struct HeadsPerSlice<N>(PhantomData<N>);

impl<N: AxisName> AxisName for HeadsPerSlice<N> {
    const NAME: Ident = Ident::new("HeadsPerSlice");
    const SIZE: usize = {
        assert!(N::SIZE > 0 && (N::SIZE <= 4 || N::SIZE.is_multiple_of(4)));
        if N::SIZE <= 4 { 1 } else { N::SIZE / 4 }
    };
}

/// A panel of heads in the slices that normalized them, each row times its own coefficients.
impl<Head: AxisName, Chips: M + 'static, N: AxisName, R: AxisName> Mul
    for (
        &Normalized<N, R, Head, Chips>,
        [&Coefficients<R, Head, Chips>; 2],
    )
{
    type Output = HbmTensor<bf16, Chips, m![R, N, Head]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, [low, high]) = self;
        type Groups<R> = m![R / (R / 2)];
        type Lanes<R, N> = m![R % (R / 2), N / ({ Symbol<HeadsPerSlice<N>> }) # 4];
        type Local<N> = m![N % ({ Symbol<HeadsPerSlice<N>> })];
        type HalfWidth<H> = Symbol<Row<H>>;
        const {
            assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(2) && R::SIZE / 2 * 4 <= 256);
            assert!((Head::SIZE / 2).is_multiple_of(normalization::Chunk::<Head>::SIZE));
        }
        type Products<N, H> = m![{ Local<N> }, OutputHalf, InputHalf, { HalfWidth<H> }];
        type Factors<H> = m![OutputHalf, InputHalf, { HalfWidth<H> }];
        type FactorView<H> = m![OutputHalf, InputHalf = 1 #{!} 2, { HalfWidth<H> }];
        type Rotated<N, H> = m![{ Local<N> }, OutputHalf, { HalfWidth<H> }];
        let mut values = dm::<bf16, Chips, Groups<R>, Lanes<R, N>, Products<N, Head>>();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        normalization::Cluster,
                        m![{ m![InputHalf, { HalfWidth<Head> } / ({ Symbol<normalization::Chunk<Head>> })] } # 256],
                        m![N, R, { HalfWidth<Head> } % ({ Symbol<normalization::Chunk<Head>> })],
                    >,
                    _,
                >(input.view()),
                values.view_mut(),
            ),
        );
        let mut factors: DmTensor<bf16, Chips, Groups<R>, Lanes<R, N>, Factors<Head>> = dm();
        let mut land = |device: &mut Device, data: &Coefficients<R, Head, Chips>, half| {
            let data = view::relabel::<
                HbmTensorView<_, Chips, m![R, OutputHalf, { HalfWidth<Head> }]>,
                _,
            >(data.view());
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    data,
                    view::tile::<m![InputHalf], 1, FactorView<Head>, _>(factors.view_mut(), half),
                ),
            );
        };
        land(device, low, 0);
        land(device, high, 1);
        type Order<Outer, H> = Packets<
            m![{ Outer }, InputHalf, { HalfWidth<H> } / 8],
            m![{ HalfWidth<H> } % 8],
            m![{ HalfWidth<H> } % 8],
            m![{ Outer }, InputHalf, { HalfWidth<H> } / 16],
            m![{ HalfWidth<H> } % 16],
        >;
        let factors = contramap::<
            VrfTensor<f32, Chips, Groups<R>, Lanes<R, N>, Factors<Head>>,
            { Transport::Direct(Tu::Sub) },
            Order<m![OutputHalf], Head>,
            _,
        >(&mut *device, factors.view());
        // Round each product to BF16 before summing to match the scalar contract.
        let products = map(
            &mut *device,
            Map::<
                DmTensor<bf16, Chips, Groups<R>, Lanes<R, N>, Products<N, Head>>,
                Order<m![{ Local<N> }, OutputHalf], Head>,
            >::fours(|x| x.mul(&factors)),
            values.view(),
        );
        let output = zip_with(
            &mut *device,
            ZipWith::<
                DmTensor<bf16, Chips, Groups<R>, Lanes<R, N>, Rotated<N, Head>>,
                Unzip<InputHalf, m![{ Local<N> }, OutputHalf], m![{ HalfWidth<Head> } / 16], 16>,
            >::on(|halves| halves.zip_add()),
            products.view(),
        );
        let output = view::relabel::<
            DmTensor<_, Chips, Groups<R>, Lanes<R, N>, m![{ Local<N> }, Head]>,
            _,
        >(output);
        contramap::<HbmTensor<bf16, Chips, m![R, N, Head]>, { Transport::Tdma }, (), _>(
            device, &output,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::elementwise::mul;
    use furiosa_opt_std::runtime::launch;

    axes![Panel = 128, Heads = 4, Head = 128, Width = 512];
    type Chip = m![1];
    type Input = HbmTensor<bf16, Chip, m![Panel, Heads, Head]>;

    #[device(chip = 1)]
    fn rotate(
        device: &mut Device,
        input: &Input,
        (low, high): (&Coefficients<Panel, Head>, &Coefficients<Panel, Head>),
    ) -> HbmTensor<bf16, Chip, m![Panel, Heads, Head]> {
        let heads: Normalized<Heads, Panel, Head, Chip> =
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, input);
        mul(device, (&heads, [low, high]))
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rounds_each_product_to_bf16() {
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
        let value = |at: usize| sign(at) * magnitude(at) * (at / Head::SIZE % 3 + 1) as f32;
        let input = HostTensor::<bf16, m![Panel, Heads, Head]>::from_vec(
            (0..Panel::SIZE * Width::SIZE).map(|at| bf16::from_f32(value(at))),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let coefficients = |value: &dyn Fn(usize) -> bf16| {
            HostTensor::<bf16, m![Panel, Head]>::from_vec((0..Panel::SIZE * Head::SIZE).map(value))
        };
        let coefficients: (Coefficients<Panel, Head>, Coefficients<Panel, Head>) = (
            coefficients(&low).to_hbm(&mut device.pdma).await.unwrap(),
            coefficients(&high).to_hbm(&mut device.pdma).await.unwrap(),
        );
        let actual = launch(
            rotate,
            (&mut device, &input, (&coefficients.0, &coefficients.1)),
        )
        .await
        .unwrap()
        .to_host::<m![Panel, Heads, Head]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
        for (at, got) in actual.iter().enumerate() {
            let pair = at % (Head::SIZE / 2);
            let head = at / Head::SIZE * Head::SIZE;
            let coefficient = at / Width::SIZE * Head::SIZE + at % Head::SIZE;
            let a = low(coefficient).to_f32() * value(head + pair);
            let b = high(coefficient).to_f32() * value(head + pair + Head::SIZE / 2);
            let want = bf16::from_f32(bf16::from_f32(a).to_f32() + bf16::from_f32(b).to_f32());
            assert_eq!(got.to_bits(), want.to_bits(), "cell {at}");
        }
    }
}
