//! Complex products: the channels of a vector's first half are real parts, those of its second half
//! imaginary ones, and each is multiplied by a complex coefficient of its own.
//!
//! - `low` holds what the first input half gives to either output half, `[cos | sin]`.
//! - `high` holds what the second one gives, `[-sin | cos]`.

use super::Mul;
use crate::functional::embedding::Embedding;
use crate::primitives::order::{Interleaved, Lanes as _, Packets, Turned};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Map, Transport, Unit, ZipWith, contramap, map, zip_with};
use crate::tensor::layout::BroadcastClusters;
use crate::tensor::{Chip, dm, layout::Flat, live, prelude::*, view};
use core::marker::PhantomData;

mod heads;
mod shared;
mod strip;

// The half a value is read from, and the half a product goes to.
axes![InputHalf = 2, OutputHalf = 2];

/// A channel's place in either half of a head.
#[derive(Clone, Debug)]
pub struct Row<Head>(PhantomData<Head>);

impl<Head: AxisName> AxisName for Row<Head> {
    const NAME: Ident = Ident::new("Row");
    const SIZE: usize = Head::SIZE / 2;
}

/// One input half's coefficients of each of `R`, over the channels of a head.
pub type Coefficients<R, Head, P = Chip> = HbmTensor<bf16, P, m![R, Head]>;

/// The rows whose coefficients a gather moves at once.
pub(crate) type Tile = live::Rows<128>;

/// The coefficients of `S` tiles of rows, gathered from a table.
pub(crate) type Gathered<S, Half> = HbmTensor<bf16, Chip, m![S, Tile, OutputHalf, InputHalf, Half]>;

/// Coefficients of `F` tiles: a slice holds those of the rows it projects.
pub(crate) type Turns<P, C, S, F, T, Head> = DmTensor<bf16, P, C, S, m![{ F }, T % 8, Head]>;

/// Rows `Outer` of BF16 values `Width`, sixteen a fetch.
type Sixteens<Outer, Width> = Packets<
    m![{ Outer }, { Width } / 8],
    m![{ Width } % 8],
    m![{ Width } % 8],
    m![{ Outer }, { Width } / 16],
    m![{ Width } % 16],
>;

/// The rows whose coefficients a slice's registers hold at once.
#[derive(Clone, Debug)]
struct Registers<R, Width>(PhantomData<(R, Width)>);

impl<R: M + 'static, Width: M + 'static> AxisName for Registers<R, Width> {
    const NAME: Ident = Ident::new("Registers");
    const SIZE: usize = {
        let mut step = R::SIZE;
        while step * Width::SIZE * 8 + 1024 > 8192 || !R::SIZE.is_multiple_of(step) {
            step /= 2;
            assert!(step > 0, "the coefficients of one row exceed the registers");
        }
        step
    };
}

/// Every row times the coefficients `(low, high)` of its own row, which lie beside it in data
/// memory, on `UNIT`.
impl<const UNIT: Tu, Head: AxisName, P: M, C: M, CCoeff: M, S: Cells, SCoeff: Cells, RowElem: Cells>
    Mul
    for (
        Unit<UNIT>,
        (
            &DmTensor<bf16, P, C, S, m![{ RowElem }, Head]>,
            &DmTensor<bf16, P, CCoeff, SCoeff, m![{ RowElem }, Head]>,
            &DmTensor<bf16, P, CCoeff, SCoeff, m![{ RowElem }, Head]>,
        ),
    )
where
    Device: AsMut<TuContext<UNIT>>,
{
    type Output = DmTensor<bf16, P, C, S, m![{ RowElem }, Head]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (_, (input, low, high)) = self;
        const {
            assert!(
                C::SIZE == CCoeff::SIZE && S::SIZE == SCoeff::SIZE,
                "coefficients lie in as many clusters and slices as the rows"
            );
        }
        let (low, high) = (
            view::relabel::<DmTensorView<_, P, C, S, m![{ RowElem }, Head]>, _>(low.view()),
            view::relabel::<DmTensorView<_, P, C, S, m![{ RowElem }, Head]>, _>(high.view()),
        );
        const {
            assert!(
                Head::SIZE > 0 && Head::SIZE.is_multiple_of(32),
                "a head is a multiple of 32 channels"
            );
        }
        type FlatRows<RowElem> = Symbol<Flat<RowElem>>;
        type Step<RowElem, Head> = Symbol<Registers<RowElem, m![Head]>>;
        type Tiles<RowElem, Head> = m![{ FlatRows<RowElem> } / ({ Step<RowElem, Head> })];
        type Chunk<RowElem, Head> = m![{ FlatRows<RowElem> } % ({ Step<RowElem, Head> })];

        let low = view::relabel::<
            DmTensorView<
                _,
                P,
                C,
                S,
                m![{ Tiles<RowElem, Head> }, { Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
            >,
            _,
        >(low);
        let high = view::relabel::<
            DmTensorView<
                _,
                P,
                C,
                S,
                m![{ Tiles<RowElem, Head> }, { Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
            >,
            _,
        >(high);
        let stage_chunk = |device: &mut Device,
                           rows: DmTensorView<
            '_,
            bf16,
            P,
            C,
            S,
            m![{ Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
        >|
         -> VrfTensor<
            f32,
            P,
            C,
            S,
            m![{ Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
        > {
            contramap::<
                VrfTensor<
                    f32,
                    P,
                    C,
                    S,
                    m![{ Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
                >,
                { Transport::Direct(Tu::Sub) },
                Sixteens<m![{ Chunk<RowElem, Head> }, OutputHalf], Symbol<Row<Head>>>,
                _,
            >(device, rows)
        };
        let halves = view::relabel::<
            DmTensorView<
                _,
                P,
                C,
                S,
                m![{ Tiles<RowElem, Head> }, { Chunk<RowElem, Head> }, InputHalf, { Symbol<Row<Head>> }],
            >,
            _,
        >(input.view());
        let mut output: DmTensor<
            bf16,
            P,
            C,
            S,
            m![{ Tiles<RowElem, Head> }, { Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
        > = dm();
        let run_sub = |device: &mut Device,
                       output: &mut DmTensor<
            bf16,
            P,
            C,
            S,
            m![{ Tiles<RowElem, Head> }, { Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
        >,
                       sub: usize| {
            let stage_sub = |device: &mut Device,
                             table: DmTensorView<
                '_,
                bf16,
                P,
                C,
                S,
                m![{ Tiles<RowElem, Head> }, { Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
            >| {
                let rows = view::tile::<Tiles<RowElem, Head>, 1, m![ { Tiles<RowElem, Head> } = 1 # ({ Tiles<RowElem, Head> }), { Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> } ], _>(table, sub)
                    .unpad::<m![{ Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }]>();
                stage_chunk(device, rows)
            };
            let low = stage_sub(device, low.clone());
            let high = stage_sub(device, high.clone());
            let in_tile = view::tile::<Tiles<RowElem, Head>, 1, m![ { Tiles<RowElem, Head> } = 1 # ({ Tiles<RowElem, Head> }), { Chunk<RowElem, Head> }, InputHalf, { Symbol<Row<Head>> } ], _>(halves
                .clone(), sub)
                .unpad::<m![{ Chunk<RowElem, Head> }, InputHalf, { Symbol<Row<Head>> }]>();
            type Place<RowElem, Head> = m![{ Tiles<RowElem, Head> } = 1 #{!} ({ Tiles<RowElem, Head> }), { Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }];
            zip_with(
                device,
                ZipWith::<
                    DmTensor<bf16, P, C, S, Place<RowElem, Head>>,
                    Interleave<
                        m![{ Chunk<RowElem, Head> }, OutputHalf],
                        m![{ Symbol<Row<Head>> } / 16],
                        16,
                        InputHalf,
                        Interleaved<OutputHalf>,
                    >,
                    UNIT,
                >::on(|halves| halves.mul(&low, ()).mul1((), &high).zip_add()),
                (
                    in_tile.clone(),
                    in_tile,
                    view::tile::<Tiles<RowElem, Head>, 1, Place<RowElem, Head>, _>(
                        output.view_mut(),
                        sub,
                    ),
                ),
            );
        };
        if const { RowElem::SIZE / Registers::<RowElem, m![Head]>::SIZE <= 4 } {
            #[unroll]
            for sub in 0..const { RowElem::SIZE / Registers::<RowElem, m![Head]>::SIZE } {
                run_sub(device, &mut output, sub);
            }
        } else {
            for sub in 0..const { RowElem::SIZE / Registers::<RowElem, m![Head]>::SIZE } {
                run_sub(device, &mut output, sub);
            }
        }
        view::relabel(output)
    }
}

impl<Head: AxisName, P: M, C: M, CCoeff: M, S: Cells, SCoeff: Cells, RowElem: Cells> Mul
    for (
        &DmTensor<bf16, P, C, S, m![{ RowElem }, Head]>,
        &DmTensor<bf16, P, CCoeff, SCoeff, m![{ RowElem }, Head]>,
        &DmTensor<bf16, P, CCoeff, SCoeff, m![{ RowElem }, Head]>,
    )
{
    type Output = DmTensor<bf16, P, C, S, m![{ RowElem }, Head]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        (Unit::<{ Tu::Main }>, self).forward(device)
    }
}

/// Interleaved complex rotation over `[R, Rotated]` BF16 rows with `[R, Rotated / 2]` FP32
/// `(cos, sin)` tables (`(re*cos - im*sin, re*sin + im*cos)`; pass `-sin` for inverse RoPE).
impl<R: AxisName, Rotated: AxisName, C: M> Mul
    for (
        &HbmTensor<bf16, C, m![R, Rotated]>,
        &HbmTensor<f32, C, m![R, Rotated / 2]>,
        &HbmTensor<f32, C, m![R, Rotated / 2]>,
    )
{
    type Output = HbmTensor<bf16, C, m![R, Rotated]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(R::SIZE <= 256);
            assert!(Rotated::SIZE >= 16 && Rotated::SIZE.is_multiple_of(16));
        };
        type Half<R, Rotated, C> =
            DmTensor<f32, C, BroadcastClusters, m![R # 256], m![Rotated / 2]>;
        type HalfVrf<R, Rotated, C> =
            VrfTensor<f32, C, BroadcastClusters, m![R # 256], m![Rotated / 2]>;
        type HalfOrder<Rotated> = Packets<m![Rotated / 2 / 8], m![Rotated / 2 % 8]>;
        type PairHalf<R, Rotated, C> =
            DmTensor<f32, C, BroadcastClusters, m![R # 256], m![Rotated % 2, Rotated / 2]>;

        let (input, cos, sin) = self;
        let x_bf16 = contramap::<
            DmTensor<bf16, C, BroadcastClusters, m![R # 256], m![Rotated]>,
            { Transport::Tdma },
            (),
            _,
        >(&mut *device, input);
        let x_f32: DmTensor<f32, C, BroadcastClusters, m![R # 256], m![Rotated]> = map(
            &mut *device,
            Map::<
                DmTensor<f32, C, BroadcastClusters, m![R # 256], m![Rotated]>,
                Packets<m![Rotated / 8], m![Rotated % 8]>,
            >::on(|v| v),
            x_bf16.view(),
        );
        let x_pairs = view::relabel::<
            DmTensorView<'_, f32, C, BroadcastClusters, m![R # 256], m![Rotated / 2, Rotated % 2]>,
            _,
        >(x_f32.view());
        let split: PairHalf<R, Rotated, C> = contramap::<
            PairHalf<R, Rotated, C>,
            { Transport::Te(Tu::Main) },
            Packets<
                m![Rotated / 2],
                m![Rotated % 2 # 8],
                Turned<m![Rotated / 2 / 2, Rotated % 2], m![Rotated / 2 % 2]>,
                m![Rotated / 2],
                m![Rotated % 2],
            >,
            _,
        >(&mut *device, x_pairs);

        let cos_dm =
            contramap::<Half<R, Rotated, C>, { Transport::Tdma }, (), _>(&mut *device, cos);
        let sin_dm =
            contramap::<Half<R, Rotated, C>, { Transport::Tdma }, (), _>(&mut *device, sin);
        let cos_vrf = contramap::<
            HalfVrf<R, Rotated, C>,
            { Transport::Direct(Tu::Sub) },
            HalfOrder<Rotated>,
            _,
        >(&mut *device, cos_dm.view());
        let sin_vrf = contramap::<
            HalfVrf<R, Rotated, C>,
            { Transport::Direct(Tu::Sub) },
            HalfOrder<Rotated>,
            _,
        >(&mut *device, sin_dm.view());

        let re = view::tile::<m![Rotated % 2], 1, m![Rotated % 2 = 1 # 2, Rotated / 2], _>(
            split.view(),
            0,
        )
        .unpad::<m![Rotated / 2]>();
        let im = view::tile::<m![Rotated % 2], 1, m![Rotated % 2 = 1 # 2, Rotated / 2], _>(
            split.view(),
            1,
        )
        .unpad::<m![Rotated / 2]>();

        let re_cos: Half<R, Rotated, C> = map(
            &mut *device,
            Map::<Half<R, Rotated, C>, HalfOrder<Rotated>>::on(|r| r.fp(|r| r.mul(&cos_vrf))),
            re.clone(),
        );
        let im_sin: Half<R, Rotated, C> = map(
            &mut *device,
            Map::<Half<R, Rotated, C>, HalfOrder<Rotated>>::on(|i| i.fp(|i| i.mul(&sin_vrf))),
            im.clone(),
        );
        let im_sin_vrf = contramap::<
            HalfVrf<R, Rotated, C>,
            { Transport::Direct(Tu::Sub) },
            HalfOrder<Rotated>,
            _,
        >(&mut *device, im_sin.view());
        let re_sin: Half<R, Rotated, C> = map(
            &mut *device,
            Map::<Half<R, Rotated, C>, HalfOrder<Rotated>>::on(|r| r.fp(|r| r.mul(&sin_vrf))),
            re,
        );
        let im_cos: Half<R, Rotated, C> = map(
            &mut *device,
            Map::<Half<R, Rotated, C>, HalfOrder<Rotated>>::on(|i| i.fp(|i| i.mul(&cos_vrf))),
            im,
        );
        let re_sin_vrf = contramap::<
            HalfVrf<R, Rotated, C>,
            { Transport::Direct(Tu::Sub) },
            HalfOrder<Rotated>,
            _,
        >(&mut *device, re_sin.view());

        let mut rotated_split: PairHalf<R, Rotated, C> = dm();
        let re_out = zip_with(
            &mut *device,
            ZipWith::<Half<R, Rotated, C>>::on(|rc, is| rc.sub(is)),
            (re_cos.view(), &im_sin_vrf),
        );
        let im_out = zip_with(
            &mut *device,
            ZipWith::<Half<R, Rotated, C>>::on(|ic, rs| ic.add(rs)),
            (im_cos.view(), &re_sin_vrf),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            &mut *device,
            (
                re_out.view(),
                view::tile::<m![Rotated % 2], 1, m![Rotated % 2 = 1 #{!} 2, Rotated / 2], _>(
                    rotated_split.view_mut(),
                    0,
                ),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            &mut *device,
            (
                im_out.view(),
                view::tile::<m![Rotated % 2], 1, m![Rotated % 2 = 1 #{!} 2, Rotated / 2], _>(
                    rotated_split.view_mut(),
                    1,
                ),
            ),
        );
        let interleaved_f32: DmTensor<
            f32,
            C,
            BroadcastClusters,
            m![R # 256],
            m![Rotated / 2, Rotated % 2],
        > = contramap::<
            DmTensor<f32, C, BroadcastClusters, m![R # 256], m![Rotated / 2, Rotated % 2]>,
            { Transport::Te(Tu::Main) },
            Packets<
                m![Rotated / 2 / 2, Rotated % 2],
                m![Rotated / 2 % 2 # 8],
                Turned<m![Rotated / 2 / 2, Rotated / 2 % 2], m![Rotated % 2]>,
                m![Rotated / 2 / 2, Rotated % 2],
                m![Rotated / 2 % 2],
            >,
            _,
        >(&mut *device, rotated_split.view());
        let interleaved_flat: DmTensor<f32, C, BroadcastClusters, m![R # 256], m![Rotated]> =
            view::relabel(interleaved_f32);
        let out_bf16: DmTensor<bf16, C, BroadcastClusters, m![R # 256], m![Rotated]> = map(
            &mut *device,
            Map::<
                DmTensor<bf16, C, BroadcastClusters, m![R # 256], m![Rotated]>,
                Packets<m![Rotated / 8], m![Rotated % 8]>,
            >::on(|v| v),
            interleaved_flat.view(),
        );
        contramap::<HbmTensor<bf16, C, m![R, Rotated]>, { Transport::Tdma }, (), _>(
            device, &out_bf16,
        )
    }
}

/// The coefficients of `live` tiles of rows, gathered by position into the slots from `slot` on, a
/// tile a wave.
impl<Position: AxisName, Half: AxisName, All: AxisName, S: AxisName> Embedding<()>
    for (
        &HbmTensor<bf16, Chip, m![Position, Half, OutputHalf, InputHalf]>,
        &HbmTensor<i32, Chip, m![All]>,
        (&mut Gathered<S, Half>, usize),
        usize,
    )
{
    #[inline(always)]
    fn forward(self, context: &mut Device) {
        let (table, positions, (gathered, slot), live) = self;
        const {
            assert!(All::SIZE >= Tile::SIZE);
            assert!(S::SIZE.is_multiple_of(All::SIZE.div_ceil(Tile::SIZE)));
        }
        for wave in 0..live {
            type Halves = m![Tile / (Tile / 2)];
            type Copies = m![Tile % (Tile / 2) / 2, 1024 / Tile];
            let positions = view::tile::<m![All], { Tile::SIZE }, m![All = { Tile::SIZE } # All], _>(
                positions.view(),
                wave * Tile::SIZE,
            );
            // Two positions a slice fill a DMA word. SAFETY: the window's rows are the wave's,
            // in order.
            let positions = contramap::<
                DmTensor<i32, Chip, Halves, Copies, m![Tile % 2]>,
                { Transport::Tdma },
                (),
                _,
            >(
                context,
                view::relabel::<HbmTensorView<_, Chip, m![Tile # All]>, _>(positions),
            );
            let coefficients: DmTensor<
                bf16,
                Chip,
                Halves,
                Copies,
                m![Tile % 2, Half, OutputHalf, InputHalf],
            > = table.dma_gather_unscaled(&positions);
            let coefficients: DmTensor<
                bf16,
                Chip,
                Halves,
                Copies,
                m![Tile % 2, OutputHalf, InputHalf, Half],
            > = contramap::<
                DmTensor<_, _, _, _, _>,
                { Transport::Te(Tu::Main) },
                Packets<
                    m![Tile % 2, Half],
                    m![(OutputHalf, InputHalf) # 16],
                    Turned<m![Tile % 2, Half / 4, OutputHalf, InputHalf], m![Half % 4]>,
                    m![Tile % 2, Half],
                    m![OutputHalf, InputHalf],
                >,
                _,
            >(context, coefficients.view());
            contramap::<_, { Transport::Tdma }, (), _>(
                context,
                (
                    coefficients.view(),
                    view::tile::<m![S], 1, m![S = 1 #{!} S, Tile, OutputHalf, InputHalf, Half], _>(
                        gathered.view_mut(),
                        slot + wave,
                    ),
                ),
            );
        }
    }
}
