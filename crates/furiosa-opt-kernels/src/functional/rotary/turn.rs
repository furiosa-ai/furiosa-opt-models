//! Rotary embedding of projected heads in the slices that projected them, eight rows a slice.

use super::{Rotate, Rotation};
use crate::primitives::order::{Interleaved, Packets};
use crate::primitives::zip_with::{Interleave, Unzip};
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::{dm, prelude::*, view};

axes![Half = 2, Turned = 2];

/// Coefficients of `F` tiles: a slice holds those of the rows it projects.
pub type Turns<Chips, C, S, F, T, Head> = DmTensor<bf16, Chips, C, S, m![{ F }, T % 8, Head]>;

type Heads<Chips, C, S, T, H, Head> = DmTensor<bf16, Chips, C, S, m![T % 8, { H }, Head]>;

/// Turns the 128-channel heads of `tile` with its coefficients `(low, high)`, a turned value rounded
/// once, after its two products add.
impl<Chips: M, C: M, S: Cells, F: AxisName, T: AxisName, H: Cells, Head: AxisName>
    Rotate<Heads<Chips, C, S, T, H, Head>>
    for (
        &Heads<Chips, C, S, T, H, Head>,
        (
            &Turns<Chips, C, S, Symbol<F>, T, Head>,
            &Turns<Chips, C, S, Symbol<F>, T, Head>,
        ),
        usize,
    )
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Heads<Chips, C, S, T, H, Head> {
        let (x, (low, high), tile) = self;
        const {
            assert!(
                Head::SIZE == 128,
                "a turned head is two halves of 64 channels"
            )
        };
        let mut out: DmTensor<bf16, Chips, C, S, m![T % 8, { H }, Turned, Head % 64]> = dm();
        let operand = |device: &mut Device,
                       turns: &Turns<Chips, C, S, Symbol<F>, T, Head>,
                       part: usize|
         -> VrfTensor<f32, Chips, C, S, m![T % 4, Turned, Head % 64]> {
            let turns = view::tile::<
                m![T % 8 / 4],
                1,
                m![F = 1 # F, T % 8 / 4 = 1 # 2, T % 4, Turned, Head % 64],
                _,
            >(
                view::tile::<m![F], 1, m![F = 1 # F, T % 8, Turned, Head % 64], _>(
                    view::relabel::<DmTensorView<_, Chips, C, S, m![F, T % 8, Turned, Head % 64]>, _>(
                        turns.view(),
                    ),
                    tile,
                ),
                part,
            );
            type Order<T, Head> = Packets<
                m![T % 4, Turned, Head % 64 / 8],
                m![Head % 8],
                m![Head % 8],
                m![T % 4, Turned, Head % 64 / 16],
                m![Head % 16],
            >;
            contramap::<
                VrfTensor<f32, Chips, C, S, m![T % 4, Turned, Head % 64]>,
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
                m![T % 8 / 4 = 1 # 2, T % 4, { H }, Half, Head % 64],
                _,
            >(
                view::relabel::<DmTensorView<_, Chips, C, S, m![T % 8, { H }, Half, Head % 64]>, _>(
                    x.view(),
                ),
                part,
            );
            type Place<T, H, Head> = m![T % 8 / 4 = 1 #{!} 2, T % 4, { H }, Turned, Head % 64];
            zip_with(
                &mut *device,
                ZipWith::<
                    DmTensor<bf16, Chips, C, S, Place<T, H, Head>>,
                    Interleave<
                        m![T % 4, { H }, Turned],
                        m![Head % 64 / 16],
                        16,
                        Half,
                        Interleaved<Turned>,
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

/// Turns the heads of a launch's rows by `rotation`, each product rounded to BF16 before the two
/// add, as PyTorch rounds them.
impl<Chips: M, C: M, S: Cells, R: AxisName, H: Cells, Head: AxisName>
    Rotate<Heads<Chips, C, S, R, H, Head>>
    for (&Heads<Chips, C, S, R, H, Head>, &Rotation<Head, Chips, R>)
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Heads<Chips, C, S, R, H, Head> {
        let (x, rotation) = self;
        const {
            assert!(
                Head::SIZE == 128,
                "a turned head is two halves of 64 channels"
            )
        };
        let mut factors: DmTensor<bf16, Chips, C, S, m![R % 8, Turned, Half, Head % 64]> = dm();
        let mut land = |device: &mut Device, rows: &HbmTensor<bf16, Chips, m![R, Head]>, half| {
            let rows =
                view::relabel::<HbmTensorView<_, Chips, m![R, Turned, Head % 64]>, _>(rows.view());
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows,
                    view::tile::<m![Half], 1, m![R % 8, Turned, Half = 1 #{!} 2, Head % 64], _>(
                        factors.view_mut(),
                        half,
                    ),
                ),
            );
        };
        land(device, &rotation.low, 0);
        land(device, &rotation.high, 1);
        let mut out: DmTensor<bf16, Chips, C, S, m![R % 8, { H }, Turned, Head % 64]> = dm();
        #[unroll]
        for part in 0..2 {
            type Order<Rows, Head> = Packets<
                m![{ Rows }, Turned, Half, Head % 64 / 8],
                m![Head % 8],
                m![Head % 8],
                m![{ Rows }, Turned, Half, Head % 64 / 16],
                m![Head % 16],
            >;
            let factors = contramap::<
                VrfTensor<f32, Chips, C, S, m![R % 4, Turned, Half, Head % 64]>,
                { Transport::Direct(Tu::Sub) },
                Order<m![R % 4], Head>,
                _,
            >(
                &mut *device,
                view::tile::<
                    m![R % 8 / 4],
                    1,
                    m![ R % 8 / 4 = 1 # 2, R % 4, Turned, Half, Head % 64 ],
                    _,
                >(factors.view(), part),
            );
            let rows = view::tile::<
                m![R % 8 / 4],
                1,
                m![R % 8 / 4 = 1 # 2, R % 4, { H }, Half, Head % 64],
                _,
            >(
                view::relabel::<DmTensorView<_, Chips, C, S, m![R % 8, { H }, Half, Head % 64]>, _>(
                    x.view(),
                ),
                part,
            );
            let products = map(
                &mut *device,
                Map::<
                    DmTensor<bf16, Chips, C, S, m![R % 4, { H }, Turned, Half, Head % 64]>,
                    Order<m![R % 4, { H }], Head>,
                >::fours(|x| x.mul(&factors)),
                rows,
            );
            type Place<R, H, Head> = m![R % 8 / 4 = 1 #{!} 2, R % 4, { H }, Turned, Head % 64];
            zip_with(
                &mut *device,
                ZipWith::<
                    DmTensor<bf16, Chips, C, S, Place<R, H, Head>>,
                    Unzip<Half, m![R % 4, { H }, Turned], m![Head % 64 / 16], 16>,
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
