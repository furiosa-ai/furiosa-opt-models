//! Expanding `[Rows, Hidden]` BF16 rows into `[Rows, Streams, Hidden]` across chips.

use super::{PrefixRows, RowsHbm, StreamsHbm, TileHeight};
use crate::Op;
use crate::load::Load;
use crate::tensor::live::Live;
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Replicates each BF16 hidden row into `Streams` identical residual streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct StreamExpand<Streams>(PhantomData<Streams>);

impl<Streams> StreamExpand<Streams> {
    /// Constructs a stateless stream-expansion leaf.
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    fn tiled<Chips: M, Rows: AxisName, Hidden: AxisName>(
        device: &mut Device,
        rows: &RowsHbm<Chips, Rows, Hidden>,
        tiles: usize,
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden>
    where
        Streams: AxisName,
    {
        type Th<R> = Symbol<TileHeight<R>>;

        let mut output: StreamsHbm<Chips, Rows, Streams, Hidden> = HbmTensor::new();
        let src = rows.view();
        for tile in 0..tiles {
            #[unroll]
            for stream in 0..Streams::SIZE {
                src.tile::<
                    m![Rows / ({ Th<Rows> })],
                    1,
                    m![Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })), Rows % ({ Th<Rows> }), Hidden],
                >(tile)
                .to_hbm_view(
                    &mut device.tdma,
                    output
                        .view_mut()
                        .tile::<
                            m![Rows / ({ Th<Rows> })],
                            1,
                            m![
                                Rows / ({ Th<Rows> }) = 1 #{!} (Rows / ({ Th<Rows> })),
                                Rows % ({ Th<Rows> }),
                                Streams,
                                Hidden
                            ],
                        >(tile)
                        .tile::<
                            m![Streams],
                            1,
                            m![
                                Rows / ({ Th<Rows> }) = 1 #{!} (Rows / ({ Th<Rows> })),
                                Rows % ({ Th<Rows> }),
                                Streams = 1 #{!} Streams,
                                Hidden
                            ],
                        >(stream),
                );
            }
        }
        output
    }
}

impl<Streams> Default for StreamExpand<Streams> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>
    Op<&RowsHbm<Chips, Rows, Hidden>> for StreamExpand<Streams>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(&self, device: &mut Device, rows: &RowsHbm<Chips, Rows, Hidden>) -> Self::Output {
        let mut output: StreamsHbm<Chips, Rows, Streams, Hidden> = HbmTensor::new();
        #[unroll]
        for stream in 0..Streams::SIZE {
            rows.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![Streams], 1, m![Rows, Streams = 1 #{!} Streams, Hidden]>(stream),
            );
        }
        output
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>
    Op<&Live<RowsHbm<Chips, Rows, Hidden>, Rows>> for StreamExpand<Streams>
{
    type Output = Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &Live<RowsHbm<Chips, Rows, Hidden>, Rows>,
    ) -> Self::Output {
        let tiles = rows.count::<TileHeight<Rows>>();
        rows.with(Self::tiled(device, rows.value(), tiles))
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>
    Op<(&RowsHbm<Chips, Rows, Hidden>, &Value<Chips>)> for StreamExpand<Streams>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, count): (&RowsHbm<Chips, Rows, Hidden>, &Value<Chips>),
    ) -> Self::Output {
        let live = count.extent::<m![Rows]>();
        if const { Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) } && live <= 8 {
            type Pr = Symbol<PrefixRows<8>>;
            let mut output: StreamsHbm<Chips, Rows, Streams, Hidden> = HbmTensor::new();
            #[unroll]
            for stream in 0..Streams::SIZE {
                rows.view()
                    .tile::<m![Rows / ({ Pr })], 1, m![
                        Rows / ({ Pr }) = 1 # (Rows / ({ Pr })),
                        Rows % ({ Pr }),
                        Hidden
                    ]>(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        output
                            .view_mut()
                            .tile::<m![Rows / ({ Pr })], 1, m![
                                Rows / ({ Pr }) = 1 #{!} (Rows / ({ Pr })),
                                Rows % ({ Pr }),
                                Streams,
                                Hidden
                            ]>(0)
                            .tile::<m![Streams], 1, m![
                                Rows / ({ Pr }) = 1 #{!} (Rows / ({ Pr })),
                                Rows % ({ Pr }),
                                Streams = 1 #{!} Streams,
                                Hidden
                            ]>(stream),
                    );
            }
            output
        } else {
            let tiles = Live::<(), Rows>::read(count).count::<TileHeight<Rows>>();
            if tiles == const { Rows::SIZE / TileHeight::<Rows>::SIZE } {
                self.forward(device, rows)
            } else {
                Self::tiled(device, rows, tiles)
            }
        }
    }
}
