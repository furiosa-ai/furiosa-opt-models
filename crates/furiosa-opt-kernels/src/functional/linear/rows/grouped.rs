//! K-grouped BF16 slabs for the register-resident row contraction.
//!
//! Coefficients use `[O / 32, I / K, O % 32, I % K]`, with `K` chosen for a
//! 256-row projection. Each group holds 32 contiguous K-element output chunks;
//! each pass lands its output-column slab in DM through TDMA. The contraction
//! is shared with ordinary row projections.

use super::live::Slab;
use super::{
    B, Blocked, Bs, Chunked, Cluster, Hr, KeptOutputs, Ks, Np, PassOutputs, Result, Rows, Store,
    Weight,
};
use super::{InDm, Load, Offset, Passes, Register};
use crate::functional::linear::grouped::Layout;
use crate::primitives::{Transport, contramap};
use crate::tensor::{dm, prelude::*, scalar::Float, view};

type Tile = crate::tensor::live::Rows<256>;

/// A packed tensor borrowed for the duration of a projection.
pub(crate) struct Packed<'a, I: AxisName, O: AxisName, Chips: M>(
    pub(crate) &'a HbmTensor<bf16, Chips, Layout<I, O>>,
);

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Slab<I, O, R, Chips>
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
        contramap::<Weight<I, O, R, Chips>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<
                m![O / ({ Np<I, O, R> })],
                1,
                m![ O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })), O % ({ Np<I, O, R> }) / 32, I / ({ Ks<I, O, Tile> }), O % 32, I % ({ Ks<I, O, Tile> }) ],
                _,
            >(self.0.view(), pass),
        )
    }
}

/// Row-major grouped outputs, staged into whole HBM write units when a slice's output run is
/// shorter than a unit. Ordinary projections retain their existing sink.
pub(crate) struct GroupedOut<'a, D: Scalar, Chips: M, R: AxisName, O: AxisName>(
    pub(crate) &'a mut HbmTensor<D, Chips, m![R, O]>,
);

impl<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M>
    Store<D, I, O, R, Chips> for GroupedOut<'_, D, Chips, R, O>
{
    type Envelope = R;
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
        if const { (<KeptOutputs<I, O, R> as AxisName>::SIZE * D::BITS / 8).is_multiple_of(256) } {
            self.0.store(device, kept, (block, pass));
        } else {
            let blocked =
                view::relabel::<HbmTensorViewMut<_, Chips, Blocked<R, O>>, _>(self.0.view_mut());
            let tile = view::tile::<
                m![O / ({ Np<I, O, R> })],
                1,
                m![ { Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })), O % ({ Np<I, O, R> }) ],
                _,
            >(
                view::tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O], _>(
                    blocked, block,
                ),
                pass,
            );
            let mut rows: DmTensor<
                D,
                Chips,
                Cluster<R>,
                m![{ B<R> } % 4, { B<R> } % ({ Hr<R> }) / 4 # 64],
                m![O % ({ Np<I, O, R> })],
            > = dm();
            contramap::<_, { Transport::Tdma }, (), _>(device, (kept.view(), rows.view_mut()));
            contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), tile));
        }
    }
}

impl<I: AxisName, O: AxisName, Chips: M> Packed<'_, I, O, Chips> {
    /// `rows` projected by the packed `weight`, block by block, into the rows of `output`.
    #[inline(always)]
    pub(crate) fn project<R, Out, SourceOrder, SinkOrder, S, T>(
        &self,
        device: &mut Device,
        rows: &S,
        output: &mut T,
    ) where
        R: AxisName,
        Out: Float,
        SourceOrder: M,
        SinkOrder: M,
        S: Load<I, O, R, Chips, Order = SourceOrder>,
        T: Store<Out, I, O, R, Chips, Order = SinkOrder>,
    {
        let fill = |device: &mut Device, landed: &InDm<I, O, R, Chips, SourceOrder>| {
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                landed.view(),
            )
        };
        let last = <Bs<R> as M>::SIZE - 1;
        for pass in 0..<Passes<I, O, R> as AxisName>::SIZE {
            let mut first: InDm<I, O, R, Chips, SourceOrder> = dm();
            let mut second: InDm<I, O, R, Chips, SourceOrder> = dm();
            rows.stage(device, 0, &mut first);
            let slab = self.slab(device, pass);
            if const { <Bs<R> as M>::SIZE > 1 } {
                rows.stage(device, 1, &mut second);
            }
            let contract =
                |device: &mut Device,
                 register: &Register<I, O, R, Chips>,
                 kept: &mut Result<Out, I, O, R, Chips, SinkOrder>| {
                    <() as Offset<I, O, R, Chips>>::contract(device, (&slab, &()), register, kept)
                };
            // Two results, so that a block contracts while the block before it is stored.
            let mut kept: Result<Out, I, O, R, Chips, SinkOrder> = dm();
            let mut held: Result<Out, I, O, R, Chips, SinkOrder> = dm();
            let register = fill(device, &first);
            contract(device, &register, &mut kept);
            rows.stage(device, 2.min(last), &mut first);
            for pair in 0..last / 2 {
                let block = 2 * pair + 1;
                let next = fill(device, &second);
                contract(device, &next, &mut held);
                rows.stage(device, (block + 2).min(last), &mut second);
                output.store(device, &kept, (block - 1, pass));
                let register = fill(device, &first);
                contract(device, &register, &mut kept);
                rows.stage(device, (block + 3).min(last), &mut first);
                output.store(device, &held, (block, pass));
            }
            if const { <Bs<R> as M>::SIZE % 2 == 0 } {
                let register = fill(device, &second);
                contract(device, &register, &mut held);
                output.store(device, &kept, (last - 1, pass));
                output.store(device, &held, (last, pass));
            } else {
                output.store(device, &kept, (last, pass));
            }
        }
    }
}
