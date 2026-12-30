//! K-grouped BF16 slabs for the register-resident row contraction.
//!
//! Coefficients use `[O / 32, I / K, O % 32, I % K]`, with `K` chosen for a
//! 256-row projection. Each group holds 32 contiguous K-element output chunks;
//! each pass lands its output-column slab in DM through TDMA. The contraction
//! is shared with ordinary row projections.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::live::Slab;
use super::{
    B, Blocked, Bs, Chunked, Cluster, Hr, KeptOutputs, Ks, Np, PassOutputs, Result, Rows, Sink,
    Weight,
};
use super::{InDm, Offset, Passes, Register, Rounding, Source};
use crate::functional::linear::grouped::Layout;
use crate::primitives::{Transport, contramap};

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
            self.0.view().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / 32,
                I / ({ Ks<I, O, Tile> }),
                O % 32,
                I % ({ Ks<I, O, Tile> })
            ]>(pass),
        )
    }
}

/// Row-major grouped outputs, staged into whole HBM write units when a slice's output run is
/// shorter than a unit. Ordinary projections retain their existing sink.
pub(crate) struct Output<'a, D: Scalar, Chips: M, R: AxisName, O: AxisName>(
    pub(crate) &'a mut HbmTensor<D, Chips, m![R, O]>,
);

impl<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M>
    Sink<D, I, O, R, Chips> for Output<'_, D, Chips, R, O>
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
            let mut rows: DmTensor<
                D,
                Chips,
                Cluster<R>,
                m![{ B<R> } % 4, { B<R> } % ({ Hr<R> }) / 4 # 64],
                m![O % ({ Np<I, O, R> })],
            > = DmTensor::new();
            contramap::<_, { Transport::Tdma }, (), _>(device, (kept.view(), rows.view_mut()));
            contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), tile));
        }
    }
}

pub(super) trait Pending<D: Scalar, I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M> {
    fn store<Store>(self, device: &mut Device, store: &mut Store)
    where
        Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, E>, usize);
}

impl<D: Scalar, I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M> Pending<D, I, O, R, Chips, E>
    for ()
{
    fn store<Store>(self, _: &mut Device, _: &mut Store)
    where
        Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, E>, usize),
    {
    }
}

impl<D: Scalar, I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M> Pending<D, I, O, R, Chips, E>
    for (Result<D, I, O, R, Chips, E>, usize)
{
    fn store<Store>(self, device: &mut Device, store: &mut Store)
    where
        Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, E>, usize),
    {
        let (result, block) = self;
        store(device, &result, block);
    }
}

/// `rows` projected by the packed `weight`, block by block, into the rows of `output`.
pub(crate) fn project<I, O, R, Chips, Out, SourceOrder, SinkOrder, S, T>(
    device: &mut Device,
    weight: &Packed<'_, I, O, Chips>,
    rows: &S,
    output: &mut T,
) where
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Out: Rounding,
    SourceOrder: M,
    SinkOrder: M,
    S: Source<I, O, R, Chips, Order = SourceOrder>,
    T: Sink<Out, I, O, R, Chips, Order = SinkOrder>,
{
    for pass in 0..<Passes<I, O, R> as AxisName>::SIZE {
        let mut store =
            |device: &mut Device, kept: &Result<Out, I, O, R, Chips, SinkOrder>, block: usize| {
                output.store(device, kept, (block, pass))
            };
        let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        rows.to_dm(device, 0, &mut first);
        let slab = weight.slab(device, pass);
        if const { <Bs<R> as M>::SIZE > 1 } {
            rows.to_dm(device, 1, &mut second);
        }
        let (_, (last, block)) = trips(
            device,
            (rows, |block| block, PhantomData::<Bs<R>>),
            (first, second),
            (),
            |_: &mut Device, _, _: &mut InDm<I, O, R, Chips, SourceOrder>| {},
            |device, register, kept| {
                <() as Offset<I, O, R, Chips>>::contract(device, (&slab, &()), register, kept)
            },
            &mut store,
        );
        store(device, &last, block);
    }
}

/// Blocks `0..Blocks` of `rows`, blocks 0 and 1 landed in `first` and `second`: each block fills
/// while the one before it contracts, and is stored at its block of the rows (`place`) while the
/// one after it contracts. `pending` is stored once the first contraction is issued, and once the
/// last is issued `next` lands blocks 0 and 1 of the rows that follow. Returns those two landings
/// and the last result, not yet stored, with its block of the rows.
fn trips<Blocks, I, O, R, Chips, D, LE, RE, S, Place, P, Next, Contract, Store>(
    device: &mut Device,
    (rows, place, _): (&S, Place, PhantomData<Blocks>),
    (mut first, mut second): (InDm<I, O, R, Chips, LE>, InDm<I, O, R, Chips, LE>),
    pending: P,
    mut next: Next,
    mut contract: Contract,
    store: &mut Store,
) -> (
    (InDm<I, O, R, Chips, LE>, InDm<I, O, R, Chips, LE>),
    (Result<D, I, O, R, Chips, RE>, usize),
)
where
    Blocks: M,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    D: Scalar,
    LE: M,
    RE: M,
    S: Source<I, O, R, Chips, Order = LE>,
    Place: Fn(usize) -> usize,
    P: Pending<D, I, O, R, Chips, RE>,
    Next: FnMut(&mut Device, usize, &mut InDm<I, O, R, Chips, LE>),
    Contract: FnMut(&mut Device, &Register<I, O, R, Chips>, &mut Result<D, I, O, R, Chips, RE>),
    Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, RE>, usize),
{
    let fill = |device: &mut Device, landed: &InDm<I, O, R, Chips, LE>| {
        contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            landed.view(),
        )
    };
    let last = Blocks::SIZE - 1;
    // Two results, so that a block contracts while the block before it is stored.
    let mut kept: Result<D, I, O, R, Chips, RE> = DmTensor::new();
    let mut held: Result<D, I, O, R, Chips, RE> = DmTensor::new();
    let register = fill(device, &first);
    contract(device, &register, &mut kept);
    pending.store(device, store);
    rows.to_dm(device, 2.min(last), &mut first);
    for pair in 0..last / 2 {
        let block = 2 * pair + 1;
        let next = fill(device, &second);
        contract(device, &next, &mut held);
        rows.to_dm(device, (block + 2).min(last), &mut second);
        store(device, &kept, place(block - 1));
        let register = fill(device, &first);
        contract(device, &register, &mut kept);
        rows.to_dm(device, (block + 3).min(last), &mut first);
        store(device, &held, place(block));
    }
    if const { Blocks::SIZE % 2 == 0 } {
        let register = fill(device, &second);
        contract(device, &register, &mut held);
        store(device, &kept, place(last - 1));
        next(device, 0, &mut first);
        next(device, 1, &mut second);
        ((first, second), (held, place(last)))
    } else {
        next(device, 0, &mut first);
        next(device, 1, &mut second);
        ((first, second), (kept, place(last)))
    }
}
