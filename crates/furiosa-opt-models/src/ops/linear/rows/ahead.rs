//! Projections whose weight and rows arrive while the tensor unit computes what comes before.

use super::grouped::{Packed, Tile};
use super::live::Projection;
use super::tiled::{Pending, fill};
use super::{
    Bs, Chunked, Hr, InDm, Ks, Np, Offset, Passes, Register, Result, Rounding, Sink, Source, Weight,
};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Data memory for the one slab of a packed weight, which whatever runs before the projection lands.
pub(crate) struct Ahead<I: AxisName, O: AxisName, R: AxisName, Chips: M>(Weight<I, O, R, Chips>);

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Ahead<I, O, R, Chips> {
    pub(crate) fn new() -> Self {
        Self(DmTensor::new())
    }

    pub(crate) fn land(&mut self, device: &mut Device, weight: &Packed<'_, I, O, Chips>) {
        const {
            assert!(
                <Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE,
                "the rows' K groups differ from the packed weight's"
            );
            assert!(<Np<I, O, R> as M>::SIZE.is_multiple_of(32));
        };
        weight
            .0
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / 32,
                I / ({ Ks<I, O, Tile> }),
                O % 32,
                I % ({ Ks<I, O, Tile> })
            ]>(0)
            .to_dm_view(&mut device.tdma, self.0.view_mut());
    }
}

impl<'w, I: AxisName, O: AxisName, R: AxisName, Chips: M, Bias, Out>
    Projection<'_, I, O, R, Chips, Bias, Out, Packed<'w, I, O, Chips>>
where
    Bias: Offset<I, O, R, Chips>,
    Out: Rounding,
{
    /// The projection of `rows` by the weight in `slab`.
    pub(crate) fn landed<SourceOrder: M, SinkOrder: M, S, T>(
        &self,
        device: &mut Device,
        slab: Ahead<I, O, R, Chips>,
        rows: &S,
        output: &mut T,
    ) where
        S: Source<I, O, R, Chips, Order = SourceOrder>,
        T: Sink<Out, I, O, R, Chips, Order = SinkOrder>,
    {
        const {
            assert!(
                <Passes<I, O, R> as AxisName>::SIZE == 1,
                "the weight is one slab"
            )
        };
        let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        rows.to_dm(device, 0, &mut first);
        if const { <Bs<R> as M>::SIZE > 1 } {
            rows.to_dm(device, 1, &mut second);
        }
        let offsets = self.bias.pass(device, 0);
        let mut store =
            |device: &mut Device, kept: &Result<Out, I, O, R, Chips, SinkOrder>, block: usize| {
                output.store(device, kept, (block, 0))
            };
        let (_, (last, block)) = trips_ahead(
            device,
            (rows, |block| block, PhantomData::<Bs<R>>),
            (first, second),
            (),
            |_: &mut Device, _, _: &mut InDm<I, O, R, Chips, SourceOrder>| {},
            |device, register, kept| Bias::contract(device, (&slab.0, &offsets), register, kept),
            &mut store,
        );
        store(device, &last, block);
    }
}

/// [`trips`](super::tiled::trips) whose every block also enters the register file while the one before it contracts: the
/// register file holds two blocks, and the tensor unit does not wait for a fill. The next rows land
/// ahead of a store, which may wait for the contraction it follows.
pub(super) fn trips_ahead<Blocks, I, O, R, Chips, D, LE, RE, S, Place, P, Next, Contract, Store>(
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
    const {
        assert!(
            2 * <Hr<R> as M>::SIZE * <Ks<I, O, R> as M>::SIZE * 2 <= 64 * 1024,
            "the register file holds two blocks"
        )
    };
    let last = Blocks::SIZE - 1;
    let mut kept: Result<D, I, O, R, Chips, RE> = DmTensor::new();
    let mut held: Result<D, I, O, R, Chips, RE> = DmTensor::new();
    let register = fill::<I, O, R, Chips, LE>(device, &first);
    contract(device, &register, &mut kept);
    if const { Blocks::SIZE == 1 } {
        pending.store(device, store);
        next(device, 0, &mut first);
        next(device, 1, &mut second);
        return ((first, second), (kept, place(last)));
    }
    let mut ahead = fill::<I, O, R, Chips, LE>(device, &second);
    pending.store(device, store);
    if const { Blocks::SIZE > 2 } {
        rows.to_dm(device, 2, &mut first);
        for pair in 0..const { ((Blocks::SIZE - 1) / 2).saturating_sub(1) } {
            let block = 2 * pair + 1;
            contract(device, &ahead, &mut held);
            let register = fill::<I, O, R, Chips, LE>(device, &first);
            rows.to_dm(device, block + 2, &mut second);
            store(device, &kept, place(block - 1));
            contract(device, &register, &mut kept);
            ahead = fill::<I, O, R, Chips, LE>(device, &second);
            rows.to_dm(device, block + 3, &mut first);
            store(device, &held, place(block));
        }
        let block = 2 * (last / 2) - 1;
        contract(device, &ahead, &mut held);
        let register = fill::<I, O, R, Chips, LE>(device, &first);
        if const { Blocks::SIZE % 2 == 0 } {
            rows.to_dm(device, last, &mut second);
        } else {
            next(device, 1, &mut second);
        }
        store(device, &kept, place(block - 1));
        contract(device, &register, &mut kept);
        if const { Blocks::SIZE % 2 == 1 } {
            next(device, 0, &mut first);
            store(device, &held, place(block));
            return ((first, second), (kept, place(last)));
        }
        let register = fill::<I, O, R, Chips, LE>(device, &second);
        next(device, 0, &mut first);
        store(device, &held, place(block));
        contract(device, &register, &mut held);
    } else {
        next(device, 0, &mut first);
        contract(device, &ahead, &mut held);
    }
    next(device, 1, &mut second);
    store(device, &kept, place(last - 1));
    ((first, second), (held, place(last)))
}
