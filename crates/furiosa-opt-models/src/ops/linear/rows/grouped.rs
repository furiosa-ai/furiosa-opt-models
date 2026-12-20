//! K-grouped BF16 slabs for the register-resident row contraction.
//!
//! Coefficients use `[O / 32, I / K, O % 32, I % K]`, with `K` chosen for a
//! 256-row projection. Each group holds 32 contiguous K-element output chunks;
//! each pass lands its output-column slab in DM through TDMA. The contraction
//! is shared with ordinary row projections.

use super::live::{Projection, Slab};
use super::{
    B, Blocked, Bs, Chunked, Hr, KeptOutputs, Ks, Np, PassOutputs, Result, Rows, Sink, Weight,
};
use super::{
    InDm, Lines, Nr, Offset, Parts, Pass, Passes, Register, Rounding, RowBlock, RowPlan, Source,
    tiled,
};
use crate::Op;
use crate::specialize::contraction::{PACKED_ROWS, Store};
use crate::tensor::form::grouped::Layout;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

mod carried;

type Tile = crate::tensor::axis::Rows<PACKED_ROWS>;

/// A biased projection uses the K groups already present in the packed weights.
#[derive(Debug, Clone)]
pub(crate) struct PackedRows<R, const DEST: Store = { Store::Rows }>(PhantomData<R>);
type Activated<R> = PackedRows<R, { Store::Gelu }>;

impl<R: AxisName, const DEST: Store> RowPlan for PackedRows<R, DEST> {
    type Axis = R;
    const STORE: Option<Store> = Some(DEST);
}

/// The output fixes both the physical row axis and the scratch space of a pass.
pub(crate) trait Destination {
    type Plan: RowPlan;
}

impl<D: Scalar, Chips: M, R: AxisName, O: AxisName> Destination for Output<'_, D, Chips, R, O> {
    type Plan = PackedRows<R>;
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Destination for GeluChunks<I, O, R, Chips> {
    type Plan = Activated<R>;
}

/// A packed tensor borrowed for the duration of a projection.
pub(crate) struct Packed<'a, I: AxisName, O: AxisName, Chips: M>(
    pub(crate) &'a HbmTensor<bf16, Chips, Layout<I, O>>,
);

impl<I: AxisName, O: AxisName, R: RowPlan, Chips: M> Slab<I, O, R, Chips>
    for Packed<'_, I, O, Chips>
{
    fn slab(&self, device: &mut Device, pass: usize) -> Weight<I, O, R, Chips> {
        const {
            assert!(
                <Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE,
                "the rows' K groups differ from the packed weight's"
            );
            assert!(<Np<I, O, R> as M>::SIZE.is_multiple_of(32));
        };
        self.0
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / 32,
                I / ({ Ks<I, O, Tile> }),
                O % 32,
                I % ({ Ks<I, O, Tile> })
            ]>(pass)
            .to_dm(&mut device.tdma)
    }
}

/// All columns of a pass gathered into consecutive rows for one HBM write.
type StagedRows<D, I, O, R, Chips> = DmTensor<
    D,
    Chips,
    super::Cluster<R>,
    m![{ B<R> } % 4, { B<R> } % ({ Hr<R> }) / 4 # 64],
    m![O % ({ Np<I, O, R> })],
>;

/// Row-major grouped outputs, staged into whole HBM write units when a slice's output run is
/// shorter than a unit. Ordinary projections retain their existing sink.
pub(crate) struct Output<'a, D: Scalar, Chips: M, R: AxisName, O: AxisName>(
    pub(crate) &'a mut HbmTensor<D, Chips, m![R, O]>,
);

impl<D: MaterializableScalar, I: AxisName, O: AxisName, R: RowPlan, Chips: M>
    Sink<D, I, O, R, Chips> for Output<'_, D, Chips, R::Axis, O>
{
    type Envelope = R::Axis;
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        (block, pass): (usize, usize),
    ) {
        const {
            assert!(
                (<PassOutputs<I, O, R> as AxisName>::SIZE * D::BITS / 8).is_multiple_of(256),
                "a pass row ends inside an HBM write unit"
            )
        };
        // SAFETY: the blocks partition the rows in order; the pass selects its output columns.
        let blocked = unsafe { self.0.view_mut().reshape::<Chips, Blocked<R, O>>() };
        let tile = blocked
            .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O]>(block)
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                { B<R> },
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> })
            ]>(pass);
        if const { (<KeptOutputs<I, O, R> as AxisName>::SIZE * D::BITS / 8).is_multiple_of(256) } {
            kept.view().to_hbm_view(&mut device.tdma, tile);
        } else {
            let mut rows: StagedRows<D, I, O, R, Chips> = DmTensor::new();
            kept.view().to_dm_view(&mut device.tdma, rows.view_mut());
            rows.view().to_hbm_view(&mut device.tdma, tile);
        }
    }
}

type RowBuffer<R, W, Chips> = HbmTensor<bf16, Chips, m![R, W]>;

/// One block of rows, with each contributor's consecutive columns kept together in HBM.
pub(crate) type ColumnBlock<I, R, H, Chips> =
    HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), { B<R> }, I % ({ Symbol<H> })]>;

/// A projection with local inputs can send an earlier result after each
/// contraction. A projection receiving its inputs has no outgoing transfer.
trait BlockSend {
    const LOCAL_INPUT: bool;
    fn send(&mut self, device: &mut Device, block: usize);
}

struct Outgoing<F>(F);

impl<F: FnMut(&mut Device, usize)> BlockSend for Outgoing<F> {
    const LOCAL_INPUT: bool = true;

    fn send(&mut self, device: &mut Device, block: usize) {
        (self.0)(device, block);
    }
}

impl BlockSend for () {
    const LOCAL_INPUT: bool = false;

    fn send(&mut self, _: &mut Device, _: usize) {}
}

impl<I: AxisName, O: AxisName, R: RowPlan, Chips: M, Bias: Offset<I, O, R, Chips>>
    Projection<'_, I, O, R, Chips, Bias, bf16, Packed<'_, I, O, Chips>>
{
    /// The send reads an independent, completed projection. Start at contraction
    /// zero and finish before the last store.
    pub(crate) fn interleaved(
        &self,
        device: &mut Device,
        rows: &RowBuffer<R::Axis, I, Chips>,
        send: impl FnMut(&mut Device, usize),
    ) -> RowBuffer<R::Axis, O, Chips> {
        self.pipeline(
            device,
            |device, block, tile| Source::<I, O, R, Chips>::to_dm(rows, device, block, tile),
            Outgoing(send),
        )
    }

    /// Receive whole K groups, then broadcast locally to the original output groups.
    pub(crate) fn project_blocks<H: AxisName>(
        &self,
        device: &mut Device,
        mut receive: impl FnMut(&mut Device, usize) -> ColumnBlock<I, R::Axis, H, Chips>,
    ) -> RowBuffer<R::Axis, O, Chips> {
        const {
            assert!(I::SIZE.is_multiple_of(H::SIZE));
            assert!(H::SIZE.is_multiple_of(Chunked::<I, O, R>::SIZE));
        }
        self.pipeline(
            device,
            |device, block, tile| {
                let columns = receive(device, block);
                columns.view().to_dm_view(&mut device.tdma, tile.view_mut());
            },
            (),
        )
    }

    /// Keep the even, single-pass contraction from tiled::trips. Local inputs
    /// prefetch two blocks ahead. For peer inputs, prime only block zero and
    /// receive the next block once while the current block contracts.
    fn pipeline<S: BlockSend>(
        &self,
        device: &mut Device,
        mut land: impl FnMut(&mut Device, usize, &mut InDm<I, O, R, Chips, Lines<I, O, R>>),
        mut outgoing: S,
    ) -> RowBuffer<R::Axis, O, Chips> {
        const {
            assert!(Passes::<I, O, R>::SIZE == 1);
            assert!(R::ROWS.is_multiple_of(2 * RowBlock::<R>::SIZE));
            assert!(<Bs<R> as M>::SIZE >= 4);
        }
        let last = <Bs<R> as M>::SIZE - 1;
        let mut first = DmTensor::new();
        let mut second = DmTensor::new();
        land(device, 0, &mut first);
        let slab = self.weight.slab(device, 0);
        if const { S::LOCAL_INPUT } {
            land(device, 1, &mut second);
        }
        let offsets = self.bias.pass(device, 0);
        let fill = |device: &mut Device, landed: &InDm<I, O, R, Chips, Lines<I, O, R>>| {
            device.sub.begin(landed.view())
                .fetch::<m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32], m![{ B<R> } % 32 / 8, I % 4]>()
                .collect::<m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32], m![{ B<R> } % 32 / 8, I % 4]>()
                .to_trf()
        };
        let contract =
            |device: &mut Device,
             register: &Register<I, O, R, Chips>,
             kept: &mut Result<bf16, I, O, R, Chips, Rows<I, O, R>>| {
                Bias::contract(device, (&slab, &offsets), register, kept);
            };
        let mut result = HbmTensor::new();
        let mut output = Output(&mut result);
        let mut store =
            |device: &mut Device, kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>, block| {
                Sink::<bf16, I, O, R, Chips>::store(&mut output, device, kept, (block, 0));
            };
        let mut kept = DmTensor::new();
        let mut held = DmTensor::new();
        let register = fill(device, &first);
        contract(device, &register, &mut kept);
        if const { S::LOCAL_INPUT } {
            land(device, 2, &mut first);
        } else {
            land(device, 1, &mut second);
        }
        outgoing.send(device, 0);
        #[unroll]
        for pair in 0..const { (<Bs<R> as M>::SIZE - 1) / 2 } {
            let block = 2 * pair + 1;
            let next = fill(device, &second);
            contract(device, &next, &mut held);
            if const { S::LOCAL_INPUT } {
                land(device, (block + 2).min(last), &mut second);
            } else {
                land(device, block + 1, &mut first);
            }
            store(device, &kept, block - 1);
            outgoing.send(device, block);
            let register = fill(device, &first);
            contract(device, &register, &mut kept);
            if const { S::LOCAL_INPUT } {
                land(device, (block + 3).min(last), &mut first);
            } else {
                land(device, block + 2, &mut second);
            }
            store(device, &held, block);
            outgoing.send(device, block + 1);
        }
        let register = fill(device, &second);
        contract(device, &register, &mut held);
        store(device, &kept, last - 1);
        outgoing.send(device, last);
        store(device, &held, last);
        result
    }
}

type ActivatedRows<I, O, R> = m![
    O % ({ Np<I, O, R> }) / ({ Nr<I, O, R> }),
    { B<R> },
    O % ({ Nr<I, O, R> })
];

/// BF16 activations in [row block, up pass, kept feature chunk, row, feature] order.
/// The up sink can write all eight rows of a slice as one contiguous HBM run.
/// The reverse projection refines each kept feature chunk into its K groups.
pub(crate) struct GeluChunks<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    HbmTensor<
        bf16,
        Chips,
        m![{ Bs<Activated<R>> }, O / ({ Np<I, O, Activated<R>> }), { ActivatedRows<I, O, Activated<R>> }],
    >,
);

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> GeluChunks<I, O, R, Chips> {
    pub(crate) fn new() -> Self {
        const {
            assert!(R::SIZE.is_multiple_of(RowBlock::<R>::SIZE));
            let kept = KeptOutputs::<I, O, Activated<R>>::SIZE;
            let down_k = Chunked::<O, I, PackedRows<R>>::SIZE;
            assert!((8 * kept * size_of::<bf16>()).is_multiple_of(256));
            assert!(kept.is_multiple_of(down_k));
            assert!((down_k * size_of::<bf16>()).is_multiple_of(8));
        }
        Self(HbmTensor::new())
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Sink<bf16, I, O, Activated<R>, Chips>
    for GeluChunks<I, O, R, Chips>
{
    type Envelope = R;
    type Order = Rows<I, O, Activated<R>>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<bf16, I, O, Activated<R>, Chips, Self::Order>,
        (block, pass): (usize, usize),
    ) {
        let activated = Op::forward(
            &crate::ops::pointwise::activation::NewGelu,
            device,
            kept.view(),
        );
        let destination = self
            .0
            .view_mut()
            .tile::<m![{ Bs<Activated<R>> }], 1, m![
                { Bs<Activated<R>> } = 1 #{!} ({ Bs<Activated<R>> }),
                O / ({ Np<I, O, Activated<R>> }),
                { ActivatedRows<I, O, Activated<R>> }
            ]>(block)
            .tile::<m![O / ({ Np<I, O, Activated<R>> })], 1, m![
                { Bs<Activated<R>> } = 1 #{!} ({ Bs<Activated<R>> }),
                O / ({ Np<I, O, Activated<R>> }) = 1 #{!} (O / ({ Np<I, O, Activated<R>> })),
                { ActivatedRows<I, O, Activated<R>> }
            ]>(pass);
        activated.view().to_hbm_view(&mut device.tdma, destination);
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Source<O, I, PackedRows<R>, Chips>
    for GeluChunks<I, O, R, Chips>
{
    type Envelope = R;
    type Order = Lines<O, I, PackedRows<R>>;

    fn to_dm(
        &self,
        device: &mut Device,
        block: usize,
        landed: &mut InDm<O, I, PackedRows<R>, Chips, Self::Order>,
    ) {
        // The pass and kept chunk digits are both digits of O. TDMA distributes
        // their features to the down projection's original K slices and row layout.
        self.0
            .view()
            .tile::<m![{ Bs<Activated<R>> }], 1, m![
                { Bs<Activated<R>> } = 1 # ({ Bs<Activated<R>> }),
                O / ({ Np<I, O, Activated<R>> }),
                { ActivatedRows<I, O, Activated<R>> }
            ]>(block)
            .to_dm_view(&mut device.tdma, landed.view_mut());
    }
}

impl<'s, 't, 'w, I, O, R, Chips, Bias, Out, SourceOrder, SinkOrder, S, T> Op<(&'s S, &'t mut T)>
    for Projection<'_, I, O, R, Chips, Bias, Out, Packed<'w, I, O, Chips>>
where
    I: AxisName,
    O: AxisName,
    R: RowPlan,
    Chips: M,
    Bias: Offset<I, O, R, Chips>,
    Out: Rounding,
    SourceOrder: M,
    SinkOrder: M,
    S: Source<I, O, R, Chips, Order = SourceOrder>,
    T: Sink<Out, I, O, R, Chips, Order = SinkOrder>,
{
    type Output = ();

    fn forward(&self, device: &mut Device, (rows, output): (&'s S, &'t mut T)) {
        for pass in 0..<Passes<I, O, R> as AxisName>::SIZE {
            Pass::<_, Out, SinkOrder>(self, PhantomData).forward(
                device,
                (
                    pass,
                    rows,
                    |device: &mut Device, kept: &Result<Out, I, O, R, Chips, SinkOrder>, block| {
                        output.store(device, kept, (block, pass))
                    },
                ),
            );
        }
    }
}

impl<'i, 'o, 'w, I: AxisName, O: AxisName, R: AxisName, Chips: M, W: AxisName>
    Op<(
        &'i HbmTensor<bf16, Chips, m![R, I]>,
        (
            &'o mut HbmTensor<bf16, Chips, m![R, W]>,
            &'o mut HbmTensor<bf16, Chips, m![R, W]>,
            &'o mut HbmTensor<bf16, Chips, m![R, W]>,
        ),
    )> for Projection<'_, I, O, R, Chips, (), bf16, Packed<'w, I, O, Chips>>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, (first, second, third)): (
            &'i HbmTensor<bf16, Chips, m![R, I]>,
            (
                &'o mut HbmTensor<bf16, Chips, m![R, W]>,
                &'o mut HbmTensor<bf16, Chips, m![R, W]>,
                &'o mut HbmTensor<bf16, Chips, m![R, W]>,
            ),
        ),
    ) {
        const { assert!(O::SIZE == 3 * W::SIZE) };
        if const {
            <Passes<I, O, R> as AxisName>::SIZE == 3
                && <PassOutputs<I, O, R> as AxisName>::SIZE == W::SIZE
        } {
            let store_part = |device: &mut Device,
                              kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                              output: &mut HbmTensor<bf16, Chips, m![R, W]>,
                              block: usize| {
                // SAFETY: the blocks split the rows in order, and a part's columns are its pass's
                // outputs.
                let blocked = unsafe {
                    output
                        .view_mut()
                        .reshape::<Chips, m![{ Bs<R> }, { B<R> }, O % ({ Np<I, O, R> })]>()
                };
                let tile = blocked.tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O % ({ Np<I, O, R> })
                ]>(block);
                kept.view().to_hbm_view(&mut device.tdma, tile);
            };
            Pass::<_, bf16, Rows<I, O, R>>(self, PhantomData).forward(
                device,
                (
                    0,
                    input,
                    |device: &mut Device,
                     kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                     block| store_part(device, kept, first, block),
                ),
            );
            Pass::<_, bf16, Rows<I, O, R>>(self, PhantomData).forward(
                device,
                (
                    1,
                    input,
                    |device: &mut Device,
                     kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                     block| store_part(device, kept, second, block),
                ),
            );
            Pass::<_, bf16, Rows<I, O, R>>(self, PhantomData).forward(
                device,
                (
                    2,
                    input,
                    |device: &mut Device,
                     kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                     block| store_part(device, kept, third, block),
                ),
            );
        } else {
            let mut joint: HbmTensor<bf16, Chips, m![R, O]> = HbmTensor::new();
            self.forward(&mut *device, (input, &mut joint));
            // SAFETY: a row's outputs are its three parts in order.
            let parts = unsafe { joint.view().reshape::<Chips, m![R, Parts, W]>() };
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(0)
                .to_hbm_view(&mut device.tdma, first.view_mut());
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(1)
                .to_hbm_view(&mut device.tdma, second.view_mut());
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(2)
                .to_hbm_view(&mut device.tdma, third.view_mut());
        }
    }
}

impl<
    's,
    'w,
    I: AxisName,
    O: AxisName,
    R: RowPlan,
    Chips: M,
    Bias: Offset<I, O, R, Chips>,
    Scalar,
    D,
    SourceOrder,
    SinkOrder,
    S,
    Store,
> Op<(usize, &'s S, Store)>
    for Pass<
        '_,
        Projection<'_, I, O, R, Chips, Bias, Scalar, Packed<'w, I, O, Chips>>,
        D,
        SinkOrder,
    >
where
    D: Rounding,
    SourceOrder: M,
    SinkOrder: M,
    S: Source<I, O, R, Chips, Order = SourceOrder>,
    Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, SinkOrder>, usize),
{
    type Output = ();

    fn forward(&self, device: &mut Device, (pass, rows, mut store): (usize, &'s S, Store)) {
        let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        rows.to_dm(device, 0, &mut first);
        let slab = self.0.weight.slab(device, pass);
        if const { <Bs<R> as M>::SIZE > 1 } {
            rows.to_dm(device, 1, &mut second);
        }
        let offsets = self.0.bias.pass(device, pass);
        let (_, (last, block)) = tiled::trips(
            device,
            (rows, |block| block, PhantomData::<Bs<R>>),
            (first, second),
            (),
            |_: &mut Device, _, _: &mut InDm<I, O, R, Chips, SourceOrder>| {},
            |device, register, kept| Bias::contract(device, (&slab, &offsets), register, kept),
            &mut store,
        );
        store(device, &last, block);
    }
}

#[cfg(test)]
mod tests {
    use super::{Activated, GeluChunks, Output, PackedRows, Passes};
    use crate::load::{Context, Load};
    use crate::ops::linear::GroupedBiased;
    use crate::tensor::form::grouped::Grouped;
    use crate::tensor::parallel::{Parallel, Parallelism};
    use furiosa_opt_std::{prelude::*, runtime::launch};

    // With 8,192 rows per chip, both projections stage part of their second
    // weight slab during the first pass.
    axes![Hidden = 5120, Expanded = 13824, Rows = 8192];
    type Chips = <Parallel<4> as Parallelism>::Chip;
    type Input = HbmTensor<bf16, Chips, m![Rows, Hidden]>;
    const PERIOD: usize = 29;

    #[device(chip = 4)]
    fn feed_forward(
        device: &mut Device,
        up: &GroupedBiased<Hidden, Expanded, Chips>,
        down: &GroupedBiased<Expanded, Hidden, Chips>,
        input: &Input,
    ) -> Input {
        const {
            assert!(Passes::<Hidden, Expanded, Activated<Rows>>::SIZE > 1);
            assert!(Passes::<Expanded, Hidden, PackedRows<Rows>>::SIZE > 1);
        }
        let mut activated = GeluChunks::new();
        up.project(device, input, &mut activated);
        let mut output = HbmTensor::new();
        down.project(device, &activated, &mut Output(&mut output));
        output
    }

    fn projection<I: AxisName, O: AxisName>(
        device: &mut Device,
        weights: Vec<bf16>,
        bias: fn(usize) -> f32,
    ) -> GroupedBiased<I, O, Chips> {
        let mut cx = Context::new(device);
        let weights = HostTensor::<bf16, m![O, I]>::from_vec(weights);
        let bias = HostTensor::<f32, m![O]>::from_vec((0..O::SIZE).map(bias));
        GroupedBiased::<I, O, Chips>::new(
            Grouped::load(&mut cx, weights).unwrap(),
            HbmTensor::load(&mut cx, bias).unwrap(),
        )
    }

    fn input(row: usize, column: usize) -> bf16 {
        let class = (row * 11 + column * 5) % PERIOD;
        bf16::from_f32((class % 3) as f32 - 1.0)
    }

    fn source(feature: usize) -> usize {
        (feature * 17 + feature / Hidden::SIZE) % Hidden::SIZE
    }

    fn up_bias(feature: usize) -> f32 {
        let offset = if feature % 7 < 3 { -0.5 } else { 0.5 };
        offset - 3.0 / 4096.0
    }

    fn down_bias(column: usize) -> f32 {
        (column % 31) as f32 / 32.0 - 0.5 + 1.0 / 2048.0
    }

    // The up projection selects one input per feature. Rounding the biased
    // result gives ±0.5 or ±1.5, away from GELU's BF16 rounding thresholds.
    // Each output folds two or three such features, all with exact FP32 sums.
    fn expected(row: usize, column: usize) -> bf16 {
        let mut sum = down_bias(column);
        for feature in (column..Expanded::SIZE).step_by(Hidden::SIZE) {
            let biased = input(row, source(feature)).to_f32() + up_bias(feature);
            let x = f64::from(bf16::from_f32(biased).to_f32());
            let angle = core::f64::consts::FRAC_2_PI.sqrt() * (x + 0.044715 * x.powi(3));
            let gelu = bf16::from_f32((x * 0.5 * (1.0 + angle.tanh())) as f32);
            sum += gelu.to_f32();
        }
        bf16::from_f32(sum)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn biased_projections_preserve_gelu_across_passes_and_row_blocks() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(feed_forward.topology());
        let mut up = vec![bf16::from_bits(0); Expanded::SIZE * Hidden::SIZE];
        for feature in 0..Expanded::SIZE {
            up[feature * Hidden::SIZE + source(feature)] = bf16::from_f32(1.0);
        }
        let up = projection::<Hidden, Expanded>(&mut device, up, up_bias);
        let mut down = vec![bf16::from_bits(0); Hidden::SIZE * Expanded::SIZE];
        for feature in 0..Expanded::SIZE {
            down[(feature % Hidden::SIZE) * Expanded::SIZE + feature] = bf16::from_f32(1.0);
        }
        let down = projection::<Expanded, Hidden>(&mut device, down, down_bias);
        // The period is coprime to the row block and continues across chips.
        let period: Vec<_> = (0..PERIOD)
            .flat_map(|row| (0..Hidden::SIZE).map(move |column| input(row, column)))
            .collect();
        let rows: Input = HostTensor::<bf16, m![{ Chips }, Rows, Hidden]>::from_vec(
            period
                .iter()
                .copied()
                .cycle()
                .take(Chips::SIZE * Rows::SIZE * Hidden::SIZE),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let output = launch(feed_forward, (&mut device, &up, &down, &rows))
            .await
            .unwrap()
            .into_buffer();

        // Download only the two edge rows of every block, including the final pair.
        let stride = Hidden::SIZE * size_of::<bf16>();
        for row in (0..Rows::SIZE).step_by(256).flat_map(|at| [at, at + 255]) {
            let bytes = output
                .slice(.., row * stride..(row + 1) * stride)
                .unwrap()
                .to_host(&mut device.pdma)
                .await
                .unwrap();
            assert_eq!(bytes.len(), Chips::SIZE * stride);
            for (at, bits) in bytes.chunks_exact(2).enumerate() {
                let (chip, column) = (at / Hidden::SIZE, at % Hidden::SIZE);
                assert_eq!(
                    u16::from_le_bytes([bits[0], bits[1]]),
                    expected(chip * Rows::SIZE + row, column).to_bits(),
                    "chip {chip}, row {row}, column {column}"
                );
            }
        }
    }
}
