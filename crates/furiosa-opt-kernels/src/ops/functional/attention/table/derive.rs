//! The logical rows of a step: each packed row's position, write slot, visible length and table
//! entry, derived on the device from its history's segment table and load-time coordinates.

use super::{CACHED, Fields, Grid, LEN, Logical, Pairs, Quad, START, Segment, TABLE};
use crate::Module;
use crate::ops::primitives::method::{Main, Sub};
use crate::ops::primitives::{Along, Contramap, Fold, Map, Monoid, Ordered, Packets};
use crate::tensor::cache::Block;
use crate::tensor::mapping::{BroadcastClusters as Cluster, BroadcastSlices as Slices};
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;

/// Packed-row coordinates bound at load time, independent of request packing, a copy on each chip
/// of `Chips`, in memory `X`.
#[derive(DeviceSend)]
pub struct Derive<Rows: AxisName, Chips: M + 'static = Chip, X: Memory = Hbm> {
    /// Each row's index, a row a flit.
    pub iota: X::Tensor<i32, Chips, m![Rows, 1 # 8]>,
    /// Each row's index for every segment.
    pub grid: X::Tensor<i32, Chips, Grid<Rows>>,
    /// The four lanes of an entry quad, 0 to 3, on every row.
    pub pairs: X::Tensor<i32, Chips, Pairs<Rows>>,
}

type Cells<R, Chips> = DmTensor<i32, Chips, Cluster, Slices, Grid<R>>;

/// One value per row, a row a flit.
type Rows<R, Chips> = DmTensor<i32, Chips, Cluster, Slices, m![R, 1 # 8]>;
type RowOperand<R, Chips> = VrfTensor<i32, Chips, Cluster, Slices, m![R, 1 # 8]>;

/// One value per segment, a segment a flit.
type SegmentOperand<R, Chips> =
    VrfTensor<i32, Chips, Cluster, Slices, m![{ Symbol<Segment<R>> }, 1 # 8]>;

/// The segment table, field by field.
type Columns<R, Chips> =
    DmTensor<i32, Chips, Cluster, Slices, m![Fields, { Symbol<Segment<R>> }, 1 # 8]>;

/// Each row's logical position, write slot, visible length and table entry, from the segment
/// table of a history and its flat table of block IDs.
impl<R: AxisName, B: AxisName, Chips: M + 'static, X: Memory>
    Module<(
        &HbmTensor<i32, Chips, m![R, Fields]>,
        &HbmTensor<i32, Chips, m![B]>,
    )> for Derive<R, Chips, X>
where
    X::Tensor<i32, Chips, m![R, 1 # 8]>: Borrow<HbmTensor<i32, Chips, m![R, 1 # 8]>>,
    X::Tensor<i32, Chips, Grid<R>>: Borrow<HbmTensor<i32, Chips, Grid<R>>>,
    X::Tensor<i32, Chips, Pairs<R>>: Borrow<HbmTensor<i32, Chips, Pairs<R>>>,
{
    type Output = Logical<R, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (segments, blocks): (
            &HbmTensor<i32, Chips, m![R, Fields]>,
            &HbmTensor<i32, Chips, m![B]>,
        ),
    ) -> Self::Output {
        type Each<Time> = Packets<Time, m![1 # 8]>;
        type OfRow<R> = Each<m![R]>;
        type OfSegment<R> = Each<m![{ Symbol<Segment<R>> }]>;
        type OfCell<R> = Each<m![R, { Symbol<Segment<R>> }]>;
        type Quads<R, Chips> = DmTensor<i32, Chips, Cluster, Slices, m![R, Quad # 8]>;
        type OfQuad<R> = Packets<m![R], m![Quad # 8]>;
        let segment = Contramap::<SegmentOperand<R, Chips>, Ordered<OfSegment<R>, Sub>>::new();
        let row = Contramap::<RowOperand<R, Chips>, Ordered<OfRow<R>, Sub>>::new();
        // `cells - value` for every row and segment.
        let less = |device: &mut Device,
                    cells: &Cells<R, Chips>,
                    value: &SegmentOperand<R, Chips>|
         -> Cells<R, Chips> {
            Map::<Cells<R, Chips>, OfCell<R>>::on(Main, |cell| cell.sub(value))
                .forward(device, cells.view())
        };
        // Each row's `-sum over s of [d < 0] v_s`.
        let masked = |device: &mut Device,
                      d: &Cells<R, Chips>,
                      value: &SegmentOperand<R, Chips>|
         -> Rows<R, Chips> {
            Fold::<{ Monoid::Sum }, Rows<R, Chips>, Along<Segment<R>, OfCell<R>, m![R]>>::on(
                Main,
                |d| d.sar(31).mul(value).first(),
                |sum| sum.pad(),
            )
            .forward(device, d.view())
        };
        // Each row's value of the segment that holds it, from the two masked sums.
        let select = |device: &mut Device,
                      (starts, ends): (&Rows<R, Chips>, &Rows<R, Chips>)|
         -> Rows<R, Chips> {
            let ends = row.forward(&mut *device, ends.view());
            Map::<Rows<R, Chips>, OfRow<R>>::on(Main, |start| start.sub(&ends))
                .forward(device, starts.view())
        };
        // A field a flit in HBM first: a DMA into data memory moves whole eight-byte cells.
        let mut padded: HbmTensor<i32, Chips, m![Fields, { Symbol<Segment<R>> }, 1 # 8]> =
            HbmTensor::new();
        // SAFETY: a relabel of the segment axis, which keeps its size and order.
        unsafe {
            segments
                .view()
                .reshape::<Chips, m![{ Symbol<Segment<R>> }, Fields]>()
        }
        .to_hbm_view(&mut device.tdma, padded.view_mut());
        let columns: Columns<R, Chips> = padded.to_dm(&mut device.tdma);
        let field = |field: usize| {
            columns
                .view()
                .tile::<m![Fields], 1, m![Fields = 1 # Fields, { Symbol<Segment<R>> }, 1 # 8]>(
                    field,
                )
        };
        let start = segment.forward(&mut *device, field(START));
        let len = segment.forward(&mut *device, field(LEN));
        let table = segment.forward(&mut *device, field(TABLE));
        let grid: Cells<R, Chips> = self.grid.borrow().to_dm(&mut device.tdma);
        // d = r - start and e = r - end: negative exactly where the segment begins or ends past r.
        let d = less(device, &grid, &start);
        let e = less(device, &d, &len);
        // The segment's position offset, cached - start.
        let offset = Map::<
            DmTensor<i32, Chips, Cluster, Slices, m![{ Symbol<Segment<R>> }, 1 # 8]>,
            OfSegment<R>,
        >::on(Main, |cached| cached.sub(&start))
        .forward(&mut *device, field(CACHED));
        let offset = segment.forward(&mut *device, offset.view());
        let shift = {
            let starts = masked(device, &d, &offset);
            let ends = masked(device, &e, &offset);
            let shift = select(device, (&starts, &ends));
            row.forward(&mut *device, shift.view())
        };
        let tables = {
            let starts = masked(device, &d, &table);
            let ends = masked(device, &e, &table);
            select(device, (&starts, &ends))
        };
        let iota: Rows<R, Chips> = self.iota.borrow().to_dm(&mut device.tdma);
        let positions = Map::<Rows<R, Chips>, OfRow<R>>::on(Main, |row| row.add(&shift))
            .forward(&mut *device, iota.view());
        let lengths = Map::<Rows<R, Chips>, OfRow<R>>::on(Main, |row| row.add(&shift).plus(1))
            .forward(&mut *device, iota.view());
        // Each row's token block, flat-table entry `e = table + position / 16`: a gather moves
        // eight-byte cells, four entries, and a weight of 16 on `e`'s lane picks it.
        let operand = row.forward(&mut *device, tables.view());
        let entries = Map::<Rows<R, Chips>, OfRow<R>>::on(Main, |position| {
            position
                .shr(const { Block::SIZE.ilog2() as i32 })
                .add(&operand)
        })
        .forward(&mut *device, positions.view());
        let pairs = Map::<Rows<R, Chips>, OfRow<R>>::on(Main, |entry| {
            entry
                .and(-(Quad::SIZE as i32))
                .shl1(const { size_of::<i32>().ilog2() as i32 })
        })
        .forward(&mut *device, entries.view());
        let pairs: HbmTensor<i32, Chips, m![R]> = pairs.to_hbm(&mut device.tdma);
        // SAFETY: the flat table holds whole window rows, a multiple of four entries.
        let blocks = unsafe { blocks.view().reshape::<Chips, m![B / 4, Quad]>() };
        let ids: Quads<R, Chips> = blocks
            .gather::<m![B / 4], m![Quad]>()
            .by_byte_offsets(&pairs)
            .to_dm(&mut device.tdma);
        let entries = row.forward(&mut *device, entries.view());
        let lanes: Quads<R, Chips> = self.pairs.borrow().to_dm(&mut device.tdma);
        let weights = Map::<Quads<R, Chips>, OfQuad<R>>::on(Main, |lane| {
            lane.xor(&entries)
                .and(Quad::SIZE as i32 - 1)
                .sub(1)
                .sar(31)
                .mul(-(Block::SIZE as i32))
        })
        .forward(&mut *device, lanes.view());
        let weights = Contramap::<
            VrfTensor<i32, Chips, Cluster, Slices, m![R, Quad # 8]>,
            Ordered<OfQuad<R>, Sub>,
        >::new()
        .forward(&mut *device, weights.view());
        let first = Fold::<{ Monoid::Sum }, Rows<R, Chips>, Along<Quad, OfQuad<R>, m![R]>>::on(
            Main,
            |id| id.mul(&weights).first(),
            |sum| sum.pad(),
        )
        .forward(&mut *device, ids.view());
        let lanes = Map::<Rows<R, Chips>, OfRow<R>>::on(Main, |position| {
            position.and(const { Block::SIZE as i32 - 1 })
        })
        .forward(&mut *device, positions.view());
        let lanes = row.forward(&mut *device, lanes.view());
        let slots = Map::<Rows<R, Chips>, OfRow<R>>::on(Main, |first| first.add(&lanes))
            .forward(&mut *device, first.view());
        Logical {
            positions: positions.to_hbm(&mut device.tdma),
            slots: slots.to_hbm(&mut device.tdma),
            lengths: lengths.to_hbm(&mut device.tdma),
            tables: tables.to_hbm(&mut device.tdma),
        }
    }
}
