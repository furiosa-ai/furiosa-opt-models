//! Complex products: the channels of a vector's first half are real parts, those of its second half
//! imaginary ones, and each is multiplied by a complex coefficient of its own.
//!
//! - `low` holds what the first input half gives to either output half, `[cos | sin]`.
//! - `high` holds what the second one gives, `[-sin | cos]`.

use super::Mul;
use crate::functional::embedding::Embedding;
use crate::primitives::order::{Interleaved, Packets, Turned};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Transport, Unit, ZipWith, contramap, zip_with};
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

/// One input half's coefficients of each of `Rows`, over the channels of a head.
pub type Coefficients<Rows, Head, Chips = Chip> = HbmTensor<bf16, Chips, m![Rows, Head]>;

/// The rows whose coefficients a gather moves at once.
pub(crate) type Tile = live::Rows<128>;

/// The coefficients of `S` tiles of rows, gathered from a table.
pub(crate) type Gathered<S, Half> = HbmTensor<bf16, Chip, m![S, Tile, OutputHalf, InputHalf, Half]>;

/// Coefficients of `F` tiles: a slice holds those of the rows it projects.
pub(crate) type Turns<Chips, C, S, F, T, Head> =
    DmTensor<bf16, Chips, C, S, m![{ F }, T % 8, Head]>;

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
struct Registers<Rows, Width>(PhantomData<(Rows, Width)>);

impl<Rows: M + 'static, Width: M + 'static> AxisName for Registers<Rows, Width> {
    const NAME: Ident = Ident::new("Registers");
    const SIZE: usize = {
        let mut step = Rows::SIZE;
        while step * Width::SIZE * 8 + 1024 > 8192 || !Rows::SIZE.is_multiple_of(step) {
            step /= 2;
            assert!(step > 0, "the coefficients of one row exceed the registers");
        }
        step
    };
}

/// Every row times the coefficients `(low, high)` of its own row, which lie beside it in data
/// memory, on `UNIT`.
impl<
    const UNIT: Tu,
    Head: AxisName,
    Chips: M,
    C: M,
    CCoeff: M,
    S: Cells,
    SCoeff: Cells,
    RowElem: Cells,
> Mul
    for (
        Unit<UNIT>,
        (
            &DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
            &DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
            &DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
        ),
    )
where
    Device: AsMut<TuContext<UNIT>>,
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (_, (input, low, high)) = self;
        const {
            assert!(
                C::SIZE == CCoeff::SIZE && S::SIZE == SCoeff::SIZE,
                "coefficients lie in as many clusters and slices as the rows"
            );
        }
        let (low, high) = (
            view::relabel::<DmTensorView<_, Chips, C, S, m![{ RowElem }, Head]>, _>(low.view()),
            view::relabel::<DmTensorView<_, Chips, C, S, m![{ RowElem }, Head]>, _>(high.view()),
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
                Chips,
                C,
                S,
                m![{ Tiles<RowElem, Head> }, { Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
            >,
            _,
        >(low);
        let high = view::relabel::<
            DmTensorView<
                _,
                Chips,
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
            Chips,
            C,
            S,
            m![{ Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
        >|
         -> VrfTensor<
            f32,
            Chips,
            C,
            S,
            m![{ Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
        > {
            contramap::<
                VrfTensor<
                    f32,
                    Chips,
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
                Chips,
                C,
                S,
                m![{ Tiles<RowElem, Head> }, { Chunk<RowElem, Head> }, InputHalf, { Symbol<Row<Head>> }],
            >,
            _,
        >(input.view());
        let mut output: DmTensor<
            bf16,
            Chips,
            C,
            S,
            m![{ Tiles<RowElem, Head> }, { Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
        > = dm();
        let run_sub = |device: &mut Device,
                       output: &mut DmTensor<
            bf16,
            Chips,
            C,
            S,
            m![{ Tiles<RowElem, Head> }, { Chunk<RowElem, Head> }, OutputHalf, { Symbol<Row<Head>> }],
        >,
                       sub: usize| {
            let stage_sub = |device: &mut Device,
                             table: DmTensorView<
                '_,
                bf16,
                Chips,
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
                    DmTensor<bf16, Chips, C, S, Place<RowElem, Head>>,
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

impl<Head: AxisName, Chips: M, C: M, CCoeff: M, S: Cells, SCoeff: Cells, RowElem: Cells> Mul
    for (
        &DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
        &DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
        &DmTensor<bf16, Chips, CCoeff, SCoeff, m![{ RowElem }, Head]>,
    )
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        (Unit::<{ Tu::Main }>, self).execute(device)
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
    fn execute(self, context: &mut Device) {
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
