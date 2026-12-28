//! How a call's KV cache reaches its layers: the context a call's preparation builds from its
//! history (rotations, write slots, block tables), which every layer reads beside its own blocks.

use super::Context;
use crate::Module;
use crate::modules::language::Selected;
use crate::ops::functional::attention::table::{self, Derive, Extents, Fields, Logical};
use crate::ops::functional::linear::query::Tile;
use crate::ops::functional::rotary::{self, SplitHalf, group};
use crate::ops::functional::{
    attention::{
        full::paged,
        gqa::{Cache, Pages},
        latent::{self, Slot},
    },
    rotary::{Coefficients, Rotation},
};
use crate::tensor::cache::Blocks;
use crate::tensor::mapping::Packets;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::scalar::Value;
use crate::tensor::{live::Live, parallel::Chip};
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::fmt;
use std::marker::PhantomData;

/// Logical history operands, a copy on each chip of `Chips`; extents name segments, stored blocks
/// and selected rows, not live rows.
#[derive(DeviceSend)]
pub struct History<Segments: AxisName, Blocks: AxisName, Selected: AxisName, Chips: M = Chip> {
    pub segments: HbmTensor<i32, Chips, m![Segments, Fields]>,
    pub blocks: HbmTensor<i32, Chips, m![Blocks]>,
    pub selected: HbmTensor<i32, Chips, m![Selected]>,
    pub extents: HbmTensor<i32, Chips, m![3]>,
}

impl<Segments: AxisName, Blocks: AxisName, Selected: AxisName, Chips: M> fmt::Debug
    for History<Segments, Blocks, Selected, Chips>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("History")
            .field("segments", &self.segments)
            .field("blocks", &self.blocks)
            .field("selected", &self.selected)
            .field("extents", &self.extents)
            .finish()
    }
}

/// One attention geometry's context of a one-row step, prepared from the step's compact history.
#[derive(DeviceSend)]
pub struct Preparation<Rows: AxisName, Geometry, Chips: M + 'static = Chip, X: Memory = Hbm> {
    pub derive: Derive<Rows, Chips, X>,
    pub geometry: Geometry,
}

#[derive(DeviceSend)]
pub struct Batch<Capacity: AxisName, Reach: AxisName, Chips: M + 'static = Chip> {
    pub positions: HbmTensor<i32, Chips, m![Capacity]>,
    pub slot: HbmTensor<i32, Chips, m![Reach]>,
}

#[derive(DeviceSend)]
pub struct Operands<
    Capacity: AxisName,
    Reach: AxisName,
    Sequences: AxisName,
    Slots,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
    Chips: M + 'static = Chip,
> {
    pub batch: Batch<Capacity, Reach, Chips>,
    pub work: paged::Work<Sequences, Heads, Groups, Head, Waves, W>,
    pub selected: Selected<Capacity>,
    pub slots: PhantomData<Slots>,
}

impl<'a, R, Reach, Sequences, Slots, Heads, Groups, Head, F, Waves, W>
    Module<(
        Live<(), R>,
        &mut &'a Operands<R, Reach, Sequences, Slots, Heads, Groups, Head, Waves, W>,
    )> for SplitHalf<Head, F>
where
    F: group::Rotations<Half = rotary::Row<Head>>,
    R: AxisName,
    Reach: AxisName,
    Sequences: AxisName,
    Slots: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
{
    type Output = (
        Context<
            SplitHalf<Head, group::Rotation<Slots, rotary::Row<Head>>>,
            &'a HbmTensor<i32, Chip, m![Reach]>,
            paged::Context<'a, Sequences, Heads, Groups, Head, Waves, W, R>,
        >,
        &'a Selected<R>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (live, operands): (
            Live<(), R>,
            &mut &'a Operands<R, Reach, Sequences, Slots, Heads, Groups, Head, Waves, W>,
        ),
    ) -> Self::Output {
        const {
            assert!(Reach::SIZE >= R::SIZE);
            assert!(
                Slots::SIZE == R::SIZE.div_ceil(Tile::SIZE)
                    || Slots::SIZE == 2 * R::SIZE.div_ceil(Tile::SIZE)
            );
        };
        let operands: &'a Operands<_, _, _, _, _, _, _, Waves, W> = operands;
        let work = operands.work.read::<R>();
        let mut rotation = SplitHalf {
            frequency: HbmTensor::new(),
            head: PhantomData,
        };
        let live = live.count::<Tile>();
        Module::forward(
            self,
            &mut *device,
            group::Gather {
                positions: &operands.batch.positions,
                coefficients: &mut rotation.frequency,
                start: 0,
                live,
            },
        );
        // The queries' own rotations follow every position's in the table, and the keys' in the
        // slots.
        if const { Slots::SIZE > R::SIZE.div_ceil(Tile::SIZE) } {
            let positions = group::Tempered::<F::Position>(PhantomData)
                .forward(&mut *device, &operands.batch.positions);
            Module::forward(
                self,
                &mut *device,
                group::Gather {
                    positions: &positions,
                    coefficients: &mut rotation.frequency,
                    start: const { R::SIZE.div_ceil(Tile::SIZE) },
                    live,
                },
            );
        }
        (
            Context {
                positions: rotation,
                write: &operands.batch.slot,
                read: work,
            },
            &operands.selected,
        )
    }
}

/// The latent context of a one-row step: one derivation of the step's history, then the row's
/// logical position, slot, visible length and block IDs.
impl<Rows: AxisName, A, B: AxisName, K: AxisName>
    Module<(Live<(), Rows>, &mut (A, History<Rows, B, K>))> for Preparation<Rows, latent::Prepare>
{
    type Output = Context<Slot, Slot, latent::History<B>>;

    fn forward(
        &self,
        device: &mut Device,
        (tiles, cache): (Live<(), Rows>, &mut (A, History<Rows, B, K>)),
    ) -> Self::Output {
        let history = &cache.1;
        let logical = self
            .derive
            .forward(&mut *device, (&history.segments, &history.blocks));
        let (positions, write, read) = self
            .geometry
            .forward(device, (tiles, (&logical, &history.blocks)));
        Context {
            positions,
            write,
            read,
        }
    }
}

/// Load-time constants of the multi-row paged read at `Heads` heads of `Head` elements of `D`, for
/// `Rows` rows and `Windows` attention windows, in memory `X`.
#[derive(DeviceSend)]
pub struct Paging<
    Heads: AxisName,
    Head: AxisName,
    Rows: AxisName,
    Windows: AxisName,
    D = bf16,
    X: Memory = Hbm,
    Chips: M + 'static = Chip,
    Rotated: AxisName = Head,
> {
    /// The frequency of each coordinate, on every row.
    pub frequencies: X::Tensor<f32, Chips, m![Rows, Rotated]>,
    /// The phases and signs that turn each row's angles into its rotation.
    pub coefficients: Coefficients<Rotated, Chips, X::Tensor<f32, Chips, m![Rotated]>>,
    /// Longest visible history in tokens.
    pub window: X::Tensor<i32, Chips, m![1]>,
    /// Window `w`'s first token, negated: `-512 w` on every row.
    pub starts: X::Tensor<i32, Chips, m![Windows, { Packets<Rows> }]>,
    /// Window `w`'s first table row in bytes: `128 w` on every row.
    pub rows: X::Tensor<i32, Chips, m![Windows, { Packets<Rows> }]>,
    /// Zero on every row: a past-live row's history length.
    pub zeros: X::Tensor<i32, Chips, m![Rows]>,
    /// The middle of each window slot, `t + 1/2`, on every row.
    pub slots: X::Tensor<f32, Chips, m![Rows, Cache]>,
    pub shape: PhantomData<fn() -> (Heads, Head, D)>,
}

/// The multi-row paged context of a step: the derive recipe's logical rows, then this geometry's
/// read form; the history is the last cache operand, the others belong to the layers.
impl<
    B: AxisName,
    K: AxisName,
    A,
    Heads,
    Head,
    Rows,
    Windows,
    D,
    X: Memory,
    Chips: M + 'static,
    Rotated: AxisName,
> Module<(Live<(), Rows>, &mut (A, History<Rows, B, K, Chips>))>
    for Preparation<Rows, Paging<Heads, Head, Rows, Windows, D, X, Chips, Rotated>, Chips, X>
where
    Heads: AxisName,
    Head: AxisName,
    Rows: AxisName,
    Windows: AxisName,
    D: Scalar,
    Derive<Rows, Chips, X>: for<'h> Module<
            (
                &'h HbmTensor<i32, Chips, m![Rows, Fields]>,
                &'h HbmTensor<i32, Chips, m![B]>,
            ),
            Output = Logical<Rows, Chips>,
        >,
    Paging<Heads, Head, Rows, Windows, D, X, Chips, Rotated>: for<'l, 'h> Module<
            (
                Live<(), Rows>,
                (&'l Logical<Rows, Chips>, &'h History<Rows, B, K, Chips>),
            ),
            Output = Context<
                Rotation<Rotated, Chips, Rows>,
                HbmTensor<i32, Chips, m![Rows]>,
                Pages<Rows, Windows, Chips>,
            >,
        >,
{
    type Output = Context<
        Rotation<Rotated, Chips, Rows>,
        HbmTensor<i32, Chips, m![Rows]>,
        Pages<Rows, Windows, Chips>,
    >;

    fn forward(
        &self,
        device: &mut Device,
        (tiles, cache): (Live<(), Rows>, &mut (A, History<Rows, B, K, Chips>)),
    ) -> Self::Output {
        let history = &cache.1;
        let logical = self
            .derive
            .forward(&mut *device, (&history.segments, &history.blocks));
        self.geometry.forward(device, (tiles, (&logical, history)))
    }
}

/// The context of a step whose attention reads its host's work: each row's rotation and slot from
/// the derive recipe's logical rows, and the work as the layers borrow it.
impl<
    'x,
    B: AxisName,
    K: AxisName,
    A,
    Heads,
    Head,
    Rows,
    Windows,
    D,
    X: Memory,
    S,
    G,
    Waves,
    W,
    Chips: M + 'static,
    Rotated: AxisName,
>
    Module<(
        Live<(), Rows>,
        &mut (
            A,
            (
                History<Rows, B, K, Chips>,
                &'x paged::Work<S, Heads, G, Head, Waves, W>,
            ),
        ),
    )> for Preparation<Rows, Paging<Heads, Head, Rows, Windows, D, X, Chips, Rotated>, Chips, X>
where
    Heads: AxisName,
    Head: AxisName,
    Rows: AxisName,
    Windows: AxisName,
    D: Scalar,
    S: AxisName,
    G: AxisName,
    Waves: AxisName,
    W: AxisName,
    Derive<Rows, Chips, X>: for<'h> Module<
            (
                &'h HbmTensor<i32, Chips, m![Rows, Fields]>,
                &'h HbmTensor<i32, Chips, m![B]>,
            ),
            Output = Logical<Rows, Chips>,
        >,
    X::Tensor<f32, Chips, m![Rows, Rotated]>: Borrow<HbmTensor<f32, Chips, m![Rows, Rotated]>>,
    X::Tensor<f32, Chips, m![Rotated]>: Borrow<HbmTensor<f32, Chips, m![Rotated]>>,
{
    type Output = Context<
        Rotation<Rotated, Chips, Rows>,
        HbmTensor<i32, Chips, m![Rows]>,
        paged::Context<'x, S, Heads, G, Head, Waves, W, Rows>,
    >;

    fn forward(
        &self,
        device: &mut Device,
        (_, cache): (
            Live<(), Rows>,
            &mut (
                A,
                (
                    History<Rows, B, K, Chips>,
                    &'x paged::Work<S, Heads, G, Head, Waves, W>,
                ),
            ),
        ),
    ) -> Self::Output {
        let (history, work) = &cache.1;
        let logical = self
            .derive
            .forward(&mut *device, (&history.segments, &history.blocks));
        let geometry = &self.geometry;
        let frequencies = geometry.frequencies.borrow();
        let positions =
            table::positions::<Rows, Rotated, _>(device, frequencies, &logical.positions);
        Context {
            positions: geometry
                .coefficients
                .forward(&mut *device, (frequencies, &positions)),
            write: table::writes::<Rows, _>(
                device,
                &logical.slots,
                const { Blocks::<Heads, Head, D, Chips>::ROW_STRIDE },
            ),
            read: work.read::<Rows>(),
        }
    }
}

impl<
    G: AxisName,
    B: AxisName,
    K: AxisName,
    Heads,
    Head,
    Rows,
    Windows,
    D,
    X: Memory,
    Chips: M + 'static,
    Rotated: AxisName,
>
    Module<(
        Live<(), Rows>,
        (&Logical<Rows, Chips>, &History<G, B, K, Chips>),
    )> for Paging<Heads, Head, Rows, Windows, D, X, Chips, Rotated>
where
    Heads: AxisName,
    Head: AxisName,
    Rows: AxisName,
    Windows: AxisName,
    D: Scalar,
    X::Tensor<f32, Chips, m![Rows, Rotated]>: Borrow<HbmTensor<f32, Chips, m![Rows, Rotated]>>,
    X::Tensor<f32, Chips, m![Rotated]>: Borrow<HbmTensor<f32, Chips, m![Rotated]>>,
    X::Tensor<i32, Chips, m![1]>: Borrow<Value<Chips>>,
    X::Tensor<i32, Chips, m![Windows, { Packets<Rows> }]>:
        Borrow<HbmTensor<i32, Chips, m![Windows, { Packets<Rows> }]>>,
    X::Tensor<i32, Chips, m![Rows]>: Borrow<HbmTensor<i32, Chips, m![Rows]>>,
    X::Tensor<f32, Chips, m![Rows, Cache]>: Borrow<HbmTensor<f32, Chips, m![Rows, Cache]>>,
{
    type Output = Context<
        Rotation<Rotated, Chips, Rows>,
        HbmTensor<i32, Chips, m![Rows]>,
        Pages<Rows, Windows, Chips>,
    >;

    fn forward(
        &self,
        device: &mut Device,
        (tiles, (logical, history)): (
            Live<(), Rows>,
            (&Logical<Rows, Chips>, &History<G, B, K, Chips>),
        ),
    ) -> Self::Output {
        let (starts, frequencies) = (self.starts.borrow(), self.frequencies.borrow());
        let length = table::live(device, self.zeros.borrow(), tiles, &logical.lengths);
        let extents = Extents::new(device, (self.window.borrow(), starts), &length);
        let blocks = extents.table(
            device,
            (self.rows.borrow(), &history.blocks),
            &logical.tables,
            const { Blocks::<Heads, Head, D, Chips>::BLOCK_STRIDE },
        );
        let bias = extents.bias(device, (starts, self.slots.borrow()));
        let positions =
            table::positions::<Rows, Rotated, _>(device, frequencies, &logical.positions);
        Context {
            positions: self
                .coefficients
                .forward(&mut *device, (frequencies, &positions)),
            write: table::writes::<Rows, _>(
                device,
                &logical.slots,
                const { Blocks::<Heads, Head, D, Chips>::ROW_STRIDE },
            ),
            read: Pages {
                table: blocks,
                lengths: extents.counts,
                bias,
                rest: extents.rest,
            },
        }
    }
}
