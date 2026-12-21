//! Biased grouped projections over an even number of complete row blocks.
//! Carry the next odd block in a register while the previous result is stored.

use super::super::live::{Projection, Slab};
use super::super::{
    B, Bs, Cluster, Hr, InDm, Ks, Np, Ns, Offset, Register, Result, Sink, Slices, Source, Weight,
};
use super::{Packed, Tile};
use crate::ops::pointwise::Flat;
use crate::specialize::contraction::grouped_prefetch;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

#[derive(Debug, Clone)]
struct Columns<I, O, R, const TRANSFER: bool>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName, const TRANSFER: bool> AxisName
    for Columns<I, O, R, TRANSFER>
{
    const NAME: Ident = Ident::new("PrefetchColumns");
    const SIZE: usize = {
        let plan = grouped_prefetch(I::SIZE, O::SIZE, R::SIZE)
            .expect("carried prefetch axes require a supported projection");
        if TRANSFER {
            plan.transfer
        } else {
            plan.columns
        }
    };
}

type Prefix<I, O, R> = Symbol<Columns<I, O, R, false>>;
type Piece<I, O, R> = Symbol<Columns<I, O, R, true>>;
type Band<I, O, R, W> = m![O % ({ W }), I % ({ Ks<I, O, R> })];
type BandBuffer<I, O, R, C, W> = DmTensor<bf16, C, Cluster<R>, Slices<I, O, R>, Band<I, O, R, W>>;
type Words<I, O, R> = Symbol<Flat<Band<I, O, R, Prefix<I, O, R>>>>;
type Tail<I, O, R, C, E> = (Result<bf16, I, O, R, C, E>, Result<bf16, I, O, R, C, E>);

impl<I: AxisName, O: AxisName, R: AxisName, C: M, Bias: Offset<I, O, R, C>>
    Projection<'_, I, O, R, C, Bias, bf16, Packed<'_, I, O, C>>
{
    /// Run the same row loop for each slab. Stage the first part of the next
    /// slab only when the two-pass schedule leaves room for it in slice DM.
    pub(crate) fn carried<LE: M, RE: M>(
        &self,
        device: &mut Device,
        rows: &impl Source<I, O, R, C, Order = LE>,
        output: &mut impl Sink<bf16, I, O, R, C, Order = RE>,
    ) {
        const {
            assert!(Bs::<R>::SIZE >= 2 && Bs::<R>::SIZE.is_multiple_of(2));
        }
        if const { C::SIZE == 4 && grouped_prefetch(I::SIZE, O::SIZE, R::SIZE).is_some() } {
            let mut first = DmTensor::new();
            rows.to_dm(device, 0, &mut first);
            let mut slab = self.weight.slab(device, 0);
            let mut prefix = BandBuffer::<I, O, R, C, Prefix<I, O, R>>::new();
            let tail = self.blocks::<true, _, _>(
                device,
                (&slab, 0),
                rows,
                output,
                &mut first,
                |device, index| {
                    self.weight
                        .load_next::<R, Piece<I, O, R>, _>(device, index, &mut prefix)
                },
            );
            // After the last contraction we can overwrite the slab. The local
            // copy can overlap the final two stores before TDMA fills the rest.
            install::<I, O, R, C>(device, &prefix, &mut slab);
            drop(prefix);
            store_tail(device, output, tail, 0);
            #[unroll]
            for part in 1..const { Ns::<I, O, R>::SIZE / Prefix::<I, O, R>::SIZE } {
                self.weight
                    .load_next::<R, Prefix<I, O, R>, _>(device, part, &mut slab);
            }
            let tail =
                self.blocks::<false, _, _>(device, (&slab, 1), rows, output, &mut first, |_, _| {});
            store_tail(device, output, tail, 1);
        } else {
            for pass in 0..super::Passes::<I, O, R>::SIZE {
                let mut first = DmTensor::new();
                rows.to_dm(device, 0, &mut first);
                let slab = self.weight.slab(device, pass);
                let tail = self.blocks::<false, _, _>(
                    device,
                    (&slab, pass),
                    rows,
                    output,
                    &mut first,
                    |_, _| {},
                );
                store_tail(device, output, tail, pass);
            }
        }
    }

    /// Carry the next odd block in TRF. Peel the pairs with early transfers
    /// and the final pair so the steady loop contains only ordinary row trips.
    fn blocks<const PREFETCH: bool, LE: M, RE: M>(
        &self,
        device: &mut Device,
        (slab, pass): (&Weight<I, O, R, C>, usize),
        rows: &impl Source<I, O, R, C, Order = LE>,
        output: &mut impl Sink<bf16, I, O, R, C, Order = RE>,
        first: &mut InDm<I, O, R, C, LE>,
        mut stage: impl FnMut(&mut Device, usize),
    ) -> Tail<I, O, R, C, RE> {
        let mut second: InDm<I, O, R, C, LE> = DmTensor::new();
        rows.to_dm(device, 1, &mut second);
        let offsets = self.bias.pass(device, pass);
        let mut kept: Result<bf16, I, O, R, C, RE> = DmTensor::new();
        let mut held: Result<bf16, I, O, R, C, RE> = DmTensor::new();
        let fill = |device: &mut Device, landed: &InDm<I, O, R, C, LE>| {
            device.sub.begin(landed.view())
                .fetch::<m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32], m![{ B<R> } % 32 / 8, I % 4]>()
                .collect::<m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32], m![{ B<R> } % 32 / 8, I % 4]>()
                .to_trf()
        };
        let register = fill(device, first);
        Bias::contract(device, (slab, &offsets), &register, &mut kept);
        drop(register);
        let mut next_register = fill(device, &second);
        if const { Bs::<R>::SIZE > 2 } {
            rows.to_dm(device, 2, first);
            enum Trip {
                Stage,
                Steady,
                Last,
            }
            let mut pair =
                |device: &mut Device, index: usize, next: Register<I, O, R, C>, trip: Trip| {
                    let block = 2 * index + 1;
                    Bias::contract(device, (slab, &offsets), &next, &mut held);
                    drop(next);
                    rows.to_dm(device, block + 2, &mut second);
                    if matches!(trip, Trip::Stage) {
                        stage(device, index);
                    }
                    output.store(device, &kept, (block - 1, pass));
                    let register = fill(device, first);
                    Bias::contract(device, (slab, &offsets), &register, &mut kept);
                    drop(register);
                    if !matches!(trip, Trip::Last) {
                        rows.to_dm(device, block + 3, first);
                    } else if const { PREFETCH } {
                        rows.to_dm(device, 0, first);
                    }
                    output.store(device, &held, (block, pass));
                    fill(device, &second)
                };
            let pairs = Bs::<R>::SIZE / 2 - 1;
            let staged = const {
                if PREFETCH {
                    let plan = grouped_prefetch(I::SIZE, O::SIZE, R::SIZE)
                        .expect("carried prefetch axes require a supported projection");
                    let pieces = plan.columns / plan.transfer;
                    assert!(pieces + 2 <= Bs::<R>::SIZE / 2);
                    pieces
                } else {
                    0
                }
            };
            if const { PREFETCH } {
                #[unroll]
                for index in 0..staged {
                    next_register = pair(device, index, next_register, Trip::Stage);
                }
            }
            for index in staged..pairs - 1 {
                next_register = pair(device, index, next_register, Trip::Steady);
            }
            next_register = pair(device, pairs - 1, next_register, Trip::Last);
        }
        Bias::contract(device, (slab, &offsets), &next_register, &mut held);
        drop(next_register);
        (kept, held)
    }
}

impl<I: AxisName, O: AxisName, C: M> Packed<'_, I, O, C> {
    /// Transfer one band of the second slab from packed HBM storage to the
    /// same column offset in either the prefix buffer or the full slab.
    fn load_next<R: AxisName, W: Count, Capacity: Count>(
        &self,
        device: &mut Device,
        index: usize,
        dst: &mut BandBuffer<I, O, R, C, Capacity>,
    ) {
        const {
            assert!(W::SIZE.is_multiple_of(32));
            assert!(Ns::<I, O, R>::SIZE.is_multiple_of(W::SIZE));
            assert!(Capacity::SIZE.is_multiple_of(W::SIZE));
        }
        let source = self.0.view().tile::<m![O / ({ Np<I, O, R> })], 1, m![
            O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
            O % ({ Np<I, O, R> }) / 32, I / ({ Ks<I, O, Tile> }), O % 32, I % ({ Ks<I, O, Tile> })
        ]>(1).tile::<m![O % ({ Ns<I, O, R> }) / ({ W })], 1, m![
            O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
            O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
            O % ({ Ns<I, O, R> }) / ({ W }) = 1 # (O % ({ Ns<I, O, R> }) / ({ W })),
            O % ({ W }) / 32, I / ({ Ks<I, O, Tile> }), O % 32, I % ({ Ks<I, O, Tile> })
        ]>(index);
        let target = dst
            .view_mut()
            .tile::<m![O % ({ Capacity }) / ({ W })], 1, m![
                O % ({ Capacity }) / ({ W }) = 1 #{!} (O % ({ Capacity }) / ({ W })),
                { Band<I,O,R,W> }
            ]>(index);
        source.to_dm_view(&mut device.tdma, target);
    }
}

/// Write the final pair after the slab has been released for reuse.
fn store_tail<I: AxisName, O: AxisName, R: AxisName, C: M, RE: M>(
    device: &mut Device,
    output: &mut impl Sink<bf16, I, O, R, C, Order = RE>,
    (kept, held): Tail<I, O, R, C, RE>,
    pass: usize,
) {
    let last = Bs::<R>::SIZE - 1;
    output.store(device, &kept, (last - 1, pass));
    output.store(device, &held, (last, pass));
}

/// Copy complete 32-byte packets locally, including where a packet spans
/// adjacent 108-element down-projection chunks.
fn install<I: AxisName, O: AxisName, R: AxisName, C: M>(
    device: &mut Device,
    prefix: &BandBuffer<I, O, R, C, Prefix<I, O, R>>,
    slab: &mut Weight<I, O, R, C>,
) {
    const { assert!(Words::<I, O, R>::SIZE.is_multiple_of(16)) }
    // SAFETY: flatten contiguous BF16 chunks within each slice in wire order.
    let src = unsafe {
        prefix
            .view()
            .reshape::<C, Cluster<R>, Slices<I, O, R>, Words<I, O, R>>()
    };
    let dst = slab.view_mut().tile::<m![O % ({ Ns<I, O, R> }) / ({ Prefix<I,O,R> })], 1, m![
        O % ({ Ns<I, O, R> }) / ({ Prefix<I,O,R> }) = 1 #{!} (O % ({ Ns<I, O, R> }) / ({ Prefix<I,O,R> })),
        { Band<I,O,R,Prefix<I,O,R>> }
    ]>(0);
    // SAFETY: retain the window's outer padding and flatten the same contiguous prefix.
    let dst = unsafe {
        dst.reshape::<C, Cluster<R>, Slices<I, O, R>, m![
            O % ({ Ns<I, O, R> }) / ({ Prefix<I,O,R> }) = 1 #{!} (O % ({ Ns<I, O, R> }) / ({ Prefix<I,O,R> })),
            { Words<I, O, R> }
        ]>()
    };
    device
        .sub
        .begin(src)
        .fetch::<m![{ Words<I, O, R> } / 16], m![{ Words<I, O, R> } % 16]>()
        .collect::<m![{ Words<I, O, R> } / 16], m![{ Words<I, O, R> } % 16]>()
        .commit_trim::<m![{ Words<I, O, R> } % 16]>()
        .commit_view(dst);
}
