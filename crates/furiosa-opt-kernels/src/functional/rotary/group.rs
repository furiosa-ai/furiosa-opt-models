//! The rotation as a projection applies it a wave group at a time: coefficient tables gathered
//! by position and written beside the projected heads.

use crate::functional::embedding::Embedding;
use crate::primitives::contramap::Transposed;
use crate::primitives::order::Packets;
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::layout::{BroadcastClusters, BroadcastSlices};
use crate::tensor::memory::{Dram, Memory};
use crate::tensor::{Chip, live};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

axes![InputHalf = 2, OutputHalf = 2];

/// The rows whose coefficients a gather moves at once.
pub(crate) type Tile = live::Rows<128>;

pub type Table<Position, Half> = HbmTensor<bf16, Chip, m![Position, Half, OutputHalf, InputHalf]>;

pub type TableIn<Position, Half, X = Dram> =
    <X as Memory>::Tensor<bf16, Chip, m![Position, Half, OutputHalf, InputHalf]>;

pub(crate) type Rotation<S, Half> = HbmTensor<bf16, Chip, m![S, Tile, OutputHalf, InputHalf, Half]>;

/// Where the queries' own rotations of rows' positions lie in a table of `Position` rows, whose
/// second half holds them.
pub(crate) struct Tempered<Position>(pub(crate) PhantomData<Position>);

/// The live rows' rotations gathered by position into `coefficients`, a tile a wave.
pub(crate) struct Gather<'a, All: AxisName, S: AxisName, Half: AxisName> {
    pub(crate) positions: &'a HbmTensor<i32, Chip, m![All]>,
    pub(crate) coefficients: &'a mut Rotation<S, Half>,
    /// The slot the first tile's coefficients go to.
    pub(crate) start: usize,
    pub(crate) live: usize,
}

impl<Position: AxisName> Tempered<Position> {
    /// Each position moved into the second half of a table of `Position` rows.
    #[inline(always)]
    pub(crate) fn apply<R: AxisName>(
        device: &mut Device,
        positions: &HbmTensor<i32, Chip, m![R]>,
    ) -> HbmTensor<i32, Chip, m![R]> {
        type Positions<R> = DmTensor<i32, Chip, BroadcastClusters, BroadcastSlices, m![R]>;
        let positions = contramap::<Positions<R>, { Transport::Tdma }, (), _>(device, positions);
        let shifted = map(
            &mut *device,
            Map::<Positions<R>, Packets<m![R / 8], m![R % 8]>>::words(|position| {
                position.add(const { (Position::SIZE / 2) as i32 })
            }),
            positions.view(),
        );
        contramap::<HbmTensor<i32, Chip, m![R]>, { Transport::Tdma }, (), _>(device, &shifted)
    }
}

/// The live rows' rotations gathered by position, a tile a wave.
impl<Position: AxisName, Half: AxisName, All: AxisName, S: AxisName> Embedding<()>
    for (Gather<'_, All, S, Half>, &Table<Position, Half>)
{
    #[inline(always)]
    fn execute(self, context: &mut Device) {
        let (
            Gather {
                positions,
                coefficients,
                start: slot,
                live,
            },
            rotations,
        ) = self;
        const {
            assert!(All::SIZE >= Tile::SIZE);
            assert!(S::SIZE.is_multiple_of(All::SIZE.div_ceil(Tile::SIZE)));
        }
        for wave in 0..live {
            type Halves = m![Tile / (Tile / 2)];
            type Copies = m![Tile % (Tile / 2) / 2, 1024 / Tile];
            let (rotation, start) = (&mut *coefficients, wave * Tile::SIZE);
            let positions = positions
                .view()
                .tile::<m![All], { Tile::SIZE }, m![All = { Tile::SIZE } # All]>(start);
            // Two positions a slice fill a DMA word. SAFETY: the window's rows are the wave's,
            // in order.
            let positions = contramap::<
                DmTensor<i32, Chip, Halves, Copies, m![Tile % 2]>,
                { Transport::Tdma },
                (),
                _,
            >(context, unsafe {
                positions.reshape::<Chip, m![Tile # All]>()
            });
            let coefficients: DmTensor<
                bf16,
                Chip,
                Halves,
                Copies,
                m![Tile % 2, Half, OutputHalf, InputHalf],
            > = rotations.dma_gather_unscaled(&positions);
            let coefficients: DmTensor<
                bf16,
                Chip,
                Halves,
                Copies,
                m![Tile % 2, OutputHalf, InputHalf, Half],
            > = contramap::<
                DmTensor<_, _, _, _, _>,
                { Transport::Te(Tu::Main) },
                Transposed<
                    Packets<
                        m![Tile % 2, Half],
                        m![(OutputHalf, InputHalf) # 16],
                        m![(OutputHalf, InputHalf) # 16],
                        m![Tile % 2, Half],
                        m![OutputHalf, InputHalf],
                    >,
                    m![Tile % 2, Half / 4, OutputHalf, InputHalf],
                    m![Half % 4],
                >,
                _,
            >(context, coefficients.view());
            contramap::<_, { Transport::Tdma }, (), _>(
                context,
                (
                    coefficients.view(),
                    rotation
                        .view_mut()
                        .tile::<m![S], 1, m![S = 1 #{!} S, Tile, OutputHalf, InputHalf, Half]>(
                            slot + wave,
                        ),
                ),
            );
        }
    }
}
