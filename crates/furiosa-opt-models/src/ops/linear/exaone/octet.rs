//! Each step evaluates eight or sixteen routed groups.
//! The low group bit selects a cluster, and higher bits select a ring.
//! Preserve this order for all projections, transfer tables and outputs.
use super::balance::{Pairs, Transfers};
use super::{Chips, E};
use crate::ops::linear::kernel::{Contraction, Rounded as Round};
use crate::ops::vector::Silu as _;
use crate::tensor::axis::{Eight, Single};
use crate::tensor::form::exaone::{Experts, Local as L, Projection};
use crate::tensor::mapping::Rows as Layout;
use furiosa_opt_std::prelude::*;

// In 16-row units, active rows plus padding occupy at most 288
// slots at 256 inputs and 400 at 512. The long allocation keeps an
// extra 16 slots to fit 13 whole steps including the final lookahead.
// At 1024 inputs use the same long allocation with 32-row units.
// See split() and fill() for the bounds.
axes![
    Storage = 288,
    LongStorage = 416,
    LongPairs = 208,
    PackedPairs = 144,
    Decode = 8,
    Prefill = 16,
    Words = 8,
    Terms = 2,
    Part = 4
];
const GATE: usize = 0;
const UP: usize = 1;
const DOWN: usize = 2;
type C<Q> = m![Q % 2];
// Gate and up reduce four 1536-input partitions. Down owns
// all 512 inputs. Ring sizes are 64 and 32 slices respectively.
// Q selects the number of simultaneously restored groups. Each group
// has 512 / Q slices, split four ways over gate and up input partitions.
type GateRows<Q> = m![L % (L / (128 / Q))];
type DownRows<Q, H> = m![H % (H / (512 / Q))];
type GateSlices<Q, H> = m![Q / 2, L / (L / (128 / Q)), H / 1536];
// In prefill, reduce each input partition and move two high output bits
// from time into the four contributing slices. Each slice then supplies
// sixteen channels in the down projection broadcast. Decode retains one
// sender per four slices, including the eight-group tail.
#[derive(Clone, Debug)]
struct SenderStride<R>(core::marker::PhantomData<R>);
impl<R: AxisName> AxisName for SenderStride<R> {
    const NAME: Ident = Ident::new("SenderStride");
    const SIZE: usize = if R::SIZE >= 16 { 1 } else { 4 };
}
type Senders<Q, R> = m![L / (L / (512 / Q / ({ Symbol<SenderStride<R>> })))];
type Reduced<Q, R> = m![Q / 2, { Senders<Q, R> }, 1 # ({ Symbol<SenderStride<R>> })];
type Activated<Q, R> = m![L % (L / (512 / Q / ({ Symbol<SenderStride<R>> })))];
type DownSlices<Q, H> = m![Q / 2, H / (H / (512 / Q))];
type Tile<Q> = HbmTensor<i32, Chips, m![Q]>;
type Rows<H, R, A> = HbmTensor<bf16, Chips, m![A / 2, A % 2, R, H]>;
type Offsets<N> = HbmTensor<i32, Chips, m![N]>;
// Decode cannot use more groups than the number of routed slots.
// R names the group width (four rows directly, or eight for 16 inputs).
// Prompt groups can need the full transfer table including lookahead.
#[derive(Clone, Debug)]
pub(super) struct MaxGroups<R, Inputs = R>(std::marker::PhantomData<(R, Inputs)>);
impl<R: AxisName, Inputs: AxisName> AxisName for MaxGroups<R, Inputs> {
    const NAME: Ident = Ident::new("MaxGroups");
    const SIZE: usize = match R::SIZE {
        1 | 2 | 4 => R::SIZE * Eight::SIZE,
        // Keep narrow batches in their original 128-entry transfer map.
        8 if Inputs::SIZE <= 16 => 128,
        // At 64 rows, each occupied expert needs one route for its
        // first group and eight per additional group. This gives at
        // most 128 + (512 - 128) / 8 = 176 groups in the table.
        8 => 192,
        _ => super::balance::Capacity::SIZE,
    };
}
/// One packet per expert supplies all three projections to the same ring.
type Selected<Q, N> = DmTensor<f32, Chips, C<Q>, m![Q/2,N/Q #(512/Q)], m![Words]>;
/// Fill all slice-local copies once, then index the same step as the weights.
struct Scale<Q: AxisName, N: AxisName>(
    DmTensor<f32, Chips, C<Q>, m![Q / 2, (512 / Q)], m![N/Q,Part,1#2]>,
);
impl<Q: AxisName, N: AxisName> Scale<Q, N> {
    const WIDE_DECODE: bool = Q::SIZE == 16 && matches!(N::SIZE, 16 | 32 | 128 | 192);
    fn read(
        device: &mut Device,
        bank: &HbmTensor<f32, Chips, m![E, 8]>,
        order: &Offsets<N>,
    ) -> Selected<Q, N> {
        // SAFETY: name the eight words of each packed record.
        let bank = unsafe { bank.view().reshape::<Chips, m![E, Words]>() };
        // SAFETY: split the low group bits from each consecutive table index.
        let selected: HbmTensor<i32, Chips, m![N / Q, Q]> =
            unsafe { order.view().reshape::<Chips, m![N / Q, Q]>().alias() };
        bank.gather::<m![E], m![Words]>()
            .by_byte_offsets::<m![N / Q, Q]>(&selected)
            .to_dm(&mut device.tdma)
    }

    fn broadcast(device: &mut Device, v: Selected<Q, N>) -> Self {
        let packed: DmTensor<f32, Chips, C<Q>, m![Q / 2, (512 / Q)], m![N / Q, Words]> = device
            .sub
            .begin(v.view())
            .fetch::<m![1], m![Words]>()
            .switch::<m![Q / 2, (512 / Q)], m![N / Q]>(SwitchConfig::CustomBroadcast {
                ring_size: 512 / Q::SIZE,
            })
            .collect::<m![N / Q], m![Words]>()
            .commit_trim::<m![Words]>()
            .commit();
        // SAFETY: each packet holds four aligned pairs. The loader puts
        // the gate, up and down factors in the first word of pairs 0–2.
        Self(unsafe { packed.reshape() })
    }
    fn get<S: M, const P: usize>(
        &self,
        device: &mut Device,
        tile: usize,
    ) -> VrfTensor<f32, Chips, C<Q>, S, m![1#8]> {
        let v = device
            .sub
            .begin(
                self.0
                    .view()
                    .tile::<m![N / Q], 1, m![N/Q=1#(N/Q),Part,1#2]>(tile)
                    .tile::<m![Part], 1, m![N/Q=1#(N/Q),Part=1#4,1#2]>(P),
            )
            .fetch::<m![1], m![1#2]>()
            .collect::<m![1], m![1#8]>()
            .to_vrf::<m![1#8]>();
        // SAFETY: every slice in the selected ring owns the same factor.
        unsafe { v.reshape() }
    }
    fn pair<S: M, const P: usize>(
        &self,
        device: &mut Device,
        tile: usize,
    ) -> VrfTensor<f32, Chips, C<Q>, S, m![Terms #8]> {
        let v = device
            .sub
            .begin(
                // SAFETY: a split packet has two valid words per projection.
                unsafe {
                    self.0
                        .view()
                        .reshape::<Chips, C<Q>, m![Q / 2, (512 / Q)], m![N / Q, Part, Terms]>()
                }
                .tile::<m![N / Q], 1, m![N/Q=1#(N/Q),Part,Terms]>(tile)
                .tile::<m![Part], 1, m![N/Q=1#(N/Q),Part=1#4,Terms]>(P),
            )
            .fetch::<m![1], m![Terms]>()
            .collect::<m![1], m![Terms #8]>()
            .to_vrf::<m![Terms #8]>();
        // SAFETY: every slice in the selected ring owns the same factor.
        unsafe { v.reshape() }
    }
}

// K input columns and B output rows define one slice's weight tile.
type Codes<Q, I, S, const K: usize, B> = DmTensor<f4e2m1, Chips, C<Q>, S, m![{ B }, I % { K }]>;
type Blocks<Q, I, S, const K: usize, B> =
    DmTensor<f8e4m3, Chips, C<Q>, S, m![{ B }, I % { K } / 16]>;
type Lookup<Q, I, S, const K: usize, B> =
    TrfTensor<f8e4m3, Chips, C<Q>, S, m![1], m![{ B }, I % { K } / 16]>;
type Weight<Q, I, S, const K: usize, B> = DmTensor<bf16, Chips, C<Q>, S, m![{ B }, I % { K }]>;
type Activation<Q, R, I, S, const K: usize> =
    TrfTensor<bf16, Chips, C<Q>, S, m![{ Layout<R>::Lanes }], m![{ Layout<R>::Groups }, I % { K }]>;
type Rounded<Q, R, O, S, B> = DmTensor<bf16, Chips, C<Q>, S, m![R, { B } / 4, O % 4]>;
// Read each block twice and multiply by both parts of its reciprocal.
// This only expands the scales in slice memory. Checkpoint bytes and
// transfer offsets stay unchanged.
type Templates<Q, I, S, const K: usize, B> =
    DmTensor<bf16, Chips, C<Q>, S, m![{ B }, I % { K } / 256, Terms, I / 16 % 16]>;

// Direct decode issues either a single row of eight experts or a pair
// of rows per step. All offsets for the pair are adjacent in row order.
type Direct<R> = crate::tensor::axis::Tile<MaxGroups<R>, 16>;
#[derive(Clone, Debug)]
struct Steps<R>(core::marker::PhantomData<R>);
impl<R: AxisName> AxisName for Steps<R> {
    const NAME: Ident = Ident::new("Steps");
    const SIZE: usize = MaxGroups::<R>::SIZE / Direct::<R>::SIZE;
}
type Partials<R, H> = DmTensor<bf16, Chips, m![H / 3072], m![R #8,H%3072/96], m![Eight, H % 96]>;
type DownOutput<Q, Y, R, H> =
    DmTensor<bf16, Chips, C<Q>, DownSlices<Q, H>, m![Y,R,{DownRows<Q,H>}/4,H%4]>;
pub(super) type Gate<Q, H> = (
    Blocks<Q, H, GateSlices<Q, H>, 1536, GateRows<Q>>,
    Option<Blocks<Q, H, GateSlices<Q, H>, 1536, GateRows<Q>>>,
    Codes<Q, H, GateSlices<Q, H>, 1536, GateRows<Q>>,
);
type RowInput<Q, H, R> =
    DmTensor<bf16, Chips, C<Q>, m![Q / 2, H / (H / (512 / Q))], m![R, H % (H / (512 / Q))]>;
/// Four-row decode gives every selected expert the same four inputs.
/// In wide prefill a packed table holds source byte offsets and the
/// original activations stay in HBM. Other groups use sorted rows.
pub(super) enum Source<
    'a,
    Inputs: AxisName,
    Q: AxisName,
    H: AxisName,
    R: AxisName,
    G: AxisName,
    A: AxisName,
> {
    Shared(RowInput<Q, H, R>),
    Indexed(
        &'a super::Tokens<Inputs, H>,
        &'a HbmTensor<i32, Chips, m![A, G]>,
    ),
    Sorted(&'a Rows<H, G, A>),
}
// A gate/up TRF lane bank holds 16 rows at K=1536. The largest
// group reuses the same gate and up weights across four loads.
type Slab<R> = crate::tensor::axis::Tile<R, 16>;
type Slabs<R> = m![R / ({ Symbol<Slab<R>> })];
impl<H: AxisName> Experts<H> {
    fn factors<Q: AxisName, N: AxisName, const EARLY: bool>(
        &self,
        device: &mut Device,
        order: &Offsets<N>,
    ) -> Scale<Q, N> {
        // The loader certifies the two terms for every expert. Use them
        // whenever the global scale precedes coefficient rounding,
        // including the short-prompt and verification kernels.
        let bank = if const { EARLY } {
            &self.decode_factors
        } else {
            &self.reciprocal
        };
        let selected = Scale::<Q, N>::read(device, bank, order);
        Scale::<Q, N>::broadcast(device, selected)
    }
    fn prepare_group<Q: AxisName, N: AxisName>(
        &self,
        device: &mut Device,
        code_offsets: &Offsets<N>,
        scale_offsets: &Offsets<N>,
        tile: usize,
    ) -> Gate<Q, H> {
        let gs = gate_scales::<Q, H>(device, &self.gate_proj, &select(scale_offsets, tile));
        // For a wide decode step the extra scale transfer fits before
        // the longer gate read and keeps both template expansions together.
        let early_up = if const { Scale::<Q, N>::WIDE_DECODE } {
            Some(gate_scales::<Q, H>(
                device,
                &self.up_proj,
                &select(scale_offsets, tile),
            ))
        } else {
            None
        };
        let gc = codes::<Q, H, L, GateSlices<Q, H>, 1536, GateRows<Q>>(
            device,
            &self.gate_proj,
            &select(code_offsets, tile),
        );
        (gs, early_up, gc)
    }
    fn project_into<Q: AxisName, R: AxisName, N: AxisName, D, const EARLY: bool, Y: AxisName, V>(
        &self,
        device: &mut Device,
        input: &RowInput<Q, H, R>,
        code_offsets: &Offsets<N>,
        scale_offsets: &Offsets<N>,
        factors: &Scale<Q, N>,
        tile: usize,
        prepared: Gate<Q, H>,
        result: &mut DownOutput<Q, Y, R, H>,
        advance: impl FnOnce(&mut Device) -> V,
        next: impl FnOnce(&mut Device, V) -> D,
    ) -> D {
        const {
            assert!(matches!(R::SIZE, 1 | 4 | 8 | 16 | 32 | 64));
        }
        let codes_at = select(code_offsets, tile);
        let scales_at = select(scale_offsets, tile);
        let (gs, mut early_up, gc) = prepared;
        let mut read_up = |device: &mut Device| {
            let us = early_up
                .take()
                .unwrap_or_else(|| gate_scales::<Q, H>(device, &self.up_proj, &scales_at));
            let uc = codes::<Q, H, L, GateSlices<Q, H>, 1536, GateRows<Q>>(
                device,
                &self.up_proj,
                &codes_at,
            );
            (us, uc)
        };
        // Expand the gate scales while the gate codes arrive, then do
        // the same for up. Waiting to issue both expansions until after
        // the two reads delays the first restore on single-row decode.
        let (gate_terms, pending_up, up_terms) = if const { EARLY } {
            let gate = expand::<Q, H, GateSlices<Q, H>, 1536, GateRows<Q>, N, GATE>(
                device, &gs, factors, tile,
            );
            let pending = read_up(device);
            let up = expand::<Q, H, GateSlices<Q, H>, 1536, GateRows<Q>, N, UP>(
                device, &pending.0, factors, tile,
            );
            (Some(gate), Some(pending), Some(up))
        } else {
            (None, None, None)
        };
        let gw = restore::<Q, H, GateSlices<Q, H>, 1536, GateRows<Q>>(
            device,
            &gc,
            &gs,
            gate_terms.as_ref(),
        );
        let (us, uc) = pending_up.unwrap_or_else(|| read_up(device));
        let gate = |d: &mut Device, x: &Activation<Q, Slab<R>, H, GateSlices<Q, H>, 1536>| {
            dot::<
                Q,
                Slab<R>,
                N,
                H,
                L,
                GateSlices<Q, H>,
                Reduced<Q, Slab<R>>,
                1536,
                GateRows<Q>,
                GATE,
                EARLY,
            >(d, &gw, x, factors, tile)
        };
        let down_code = |device: &mut Device| {
            codes::<Q, L, H, DownSlices<Q, H>, 512, DownRows<Q, H>>(
                device,
                &self.down_proj,
                &codes_at,
            )
        };
        let down_scale =
            |device: &mut Device| down_scales::<Q, H>(device, &self.down_proj, &scales_at);
        // Start the down scale transfer while the main unit restores the up weights.
        let pending_scales = if const { EARLY } {
            Some(down_scale(device))
        } else {
            None
        };
        // Sixteen groups leave room for one restored matrix at a time.
        // Finish both gate slabs before allocating the up projection.
        let (early, second, tail, pending) = if const { Q::SIZE == 16 } {
            let x = broadcast(device, input, 0);
            let first = gate(device, &x);
            // With the previous step still draining, the up read can
            // extend beyond the first gate slab. Delay the down codes
            // until the second slab so the next broadcast need not wait.
            let dc = if const { R::SIZE == 64 } {
                None
            } else {
                Some(down_code(device))
            };
            let second = if const { R::SIZE >= 32 } {
                let x = broadcast(device, input, 1);
                Some(gate(device, &x))
            } else {
                None
            };
            let dc = dc.unwrap_or_else(|| down_code(device));
            let tail = if const { R::SIZE == 64 } {
                let x = broadcast(device, input, 2);
                let g = gate(device, &x);
                let x = broadcast(device, input, 3);
                Some((g, gate(device, &x)))
            } else {
                None
            };
            (Some(first), second, tail, Some(dc))
        } else {
            (None, None, None, None)
        };
        // Consume block scales before broadcasting activations into TRF.
        let uw = restore::<Q, H, GateSlices<Q, H>, 1536, GateRows<Q>>(
            device,
            &uc,
            &us,
            up_terms.as_ref(),
        );
        let up = |d: &mut Device, x: &Activation<Q, Slab<R>, H, GateSlices<Q, H>, 1536>| {
            dot::<
                Q,
                Slab<R>,
                N,
                H,
                L,
                GateSlices<Q, H>,
                Reduced<Q, Slab<R>>,
                1536,
                GateRows<Q>,
                UP,
                EARLY,
            >(d, &uw, x, factors, tile)
        };
        // Issue the indexed gather after down scales but before the first
        // up dot. A following indexed read may wait for this one to
        // complete. Use that time for the activation broadcast and dot.
        let pending_scales = if const { R::SIZE >= 32 && !EARLY } {
            Some(down_scale(device))
        } else {
            pending_scales
        };
        let early_rows = advance(device);
        let (lanes, dc, ds) = match pending {
            Some(dc) => {
                let ds = pending_scales.unwrap_or_else(|| down_scale(device));
                (broadcast(device, input, 0), dc, ds)
            }
            None => {
                let lanes = broadcast(device, input, 0);
                if let Some(ds) = pending_scales {
                    (lanes, down_code(device), ds)
                } else {
                    (lanes, down_code(device), down_scale(device))
                }
            }
        };
        // Decode can expand the down templates before the gate and up
        // dots finish. Wider groups need to release the up weights first
        // to keep both the activations and the templates in slice memory.
        let expand_down = |d: &mut Device| {
            expand::<Q, L, DownSlices<Q, H>, 512, DownRows<Q, H>, N, DOWN>(d, &ds, factors, tile)
        };
        let down = if const { EARLY && R::SIZE <= 8 } {
            Some(expand_down(device))
        } else {
            None
        };
        // The eight-group kernel reuses its activation for both projections.
        let g = match early {
            Some(g) => g,
            None => gate(device, &lanes),
        };
        let u = up(device, &lanes);
        let prepared = next(device, early_rows);
        let mut act = Rounded::<Q, R, L, Reduced<Q, Slab<R>>, Activated<Q, Slab<R>>>::new();
        multiply(device, &g, &u, &mut act, 0);
        if let Some(g) = second {
            let x = broadcast(device, input, 1);
            let u = up(device, &x);
            multiply(device, &g, &u, &mut act, 1);
        }
        if let Some((g, h)) = tail {
            let x = broadcast(device, input, 2);
            let u = up(device, &x);
            multiply(device, &g, &u, &mut act, 2);
            let x = broadcast(device, input, 3);
            let u = up(device, &x);
            multiply(device, &h, &u, &mut act, 3);
        }
        let down = if const { EARLY && R::SIZE > 8 } {
            Some(expand_down(device))
        } else {
            down
        };
        let dw =
            restore::<Q, L, DownSlices<Q, H>, 512, DownRows<Q, H>>(device, &dc, &ds, down.as_ref());

        type Band<T> = crate::tensor::axis::Tile<T, 32>;
        type Count<T> = m![T / ({ Symbol<Band<T>> })];
        type Shape<T> = m![{ Count<T> }, { Symbol<Band<T>> }];
        type LocalCols<Q, R> = m![{ Activated<Q, R> } / 4, L % 4];
        type HiddenCols<Q, H> = m![H % (H / (512 / Q)) / 4, H % 4];
        type ReadBand<R, Q> =
            m![{Count<R>}=1#({Count<R>}),{ Symbol<Band<R>> }, { LocalCols<Q, R> }];
        type WriteBand<R, Q, H, Y> =
            m![Y=1#{!}Y,{Count<R>}=1#{!}({Count<R>}),{ Symbol<Band<R>> }, { HiddenCols<Q, H> }];
        // Direct decode accumulates rows in consecutive tiles of one buffer.
        // Grouped execution flushes each projection immediately and reuses slot zero.
        let output_index = if const { Y::SIZE == 1 } { 0 } else { tile };
        // The transpose following the dot packs at most 32 rows.
        // Split larger groups without rereading the down weights.
        #[unroll]
        for i in 0..R::SIZE / Band::<R>::SIZE {
            // SAFETY: split only the leading row axis into complete
            // consecutive bands. The reads cover every input row once.
            let rows = unsafe {
                act.view()
                    .reshape::<Chips, C<Q>, Reduced<Q, Slab<R>>, m![{ Shape<R> }, { LocalCols<Q, R> }]>()
            }
            .tile::<Count<R>, 1, ReadBand<R, Q>>(i);
            type Pass<R> = Layout<Band<R>>;
            let ax: Activation<Q, Band<R>, L, DownSlices<Q, H>, 512> = device
                .sub
                .begin(rows)
                .fetch::<m![{ Pass<R>::Lanes }, { Pass<R>::Groups }], Activated<Q, R>>()
                .switch::<DownSlices<Q,H>, m![{ Pass<R>::Lanes }, { Pass<R>::Groups }, {Senders<Q, R>}]>(
                    SwitchConfig::CustomBroadcast { ring_size: 512/Q::SIZE },
                )
                .collect::<m![{ Pass<R>::Lanes }, { Pass<R>::Groups }, L / 16], m![L % 16]>()
                .to_trf();
            // SAFETY: use the same consecutive output bands. Each
            // iteration fills a disjoint subset of result rows.
            let target = unsafe {
                result.view_mut().reshape::<
                    Chips,
                    C<Q>,
                    DownSlices<Q,H>,
                    m![Y,{ Shape<R> }, { HiddenCols<Q, H> }]
                >()
            }
            .tile::<m![Y], 1, m![Y=1#{!}Y,{Shape<R>},{HiddenCols<Q,H>}]>(output_index)
            .tile::<Count<R>, 1, WriteBand<R, Q, H, Y>>(i);
            dot_into::<
                Q,
                Band<R>,
                N,
                L,
                H,
                DownSlices<Q, H>,
                DownSlices<Q, H>,
                512,
                DownRows<Q, H>,
                DOWN,
                EARLY,
                DownRows<Q, H>,
                _,
            >(device, &dw, &ax, factors, tile, target);
        }
        prepared
    }
    /// All eight experts selected for one token share one projection step.
    /// At batch two or four, each pair shares a step. Avoiding dynamic
    /// compaction saves the routing prefix, scatter and output gather.
    /// In a four-row batch a common expert can be loaded repeatedly.
    pub(super) fn octet<R: AxisName, T, U, F: FnOnce(&mut Device) -> U>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, H]>,
        codes: &Offsets<MaxGroups<R>>,
        blocks: &Offsets<MaxGroups<R>>,
        order: &Offsets<MaxGroups<R>>,
        project_shared: impl FnOnce(&mut Device) -> F,
        next: impl FnOnce(&mut Device) -> T,
    ) -> (Partials<R, H>, U, T) {
        const {
            assert!(matches!(R::SIZE, 1 | 2 | 4));
        }
        let factors = Scale::<Direct<R>, MaxGroups<R>>::read(device, &self.decode_factors, order);
        let mut prepared = self.prepare_group::<Direct<R>, _>(device, codes, blocks, 0);
        // Broadcast the selected factors while the gate codes arrive.
        let factors = Scale::<Direct<R>, MaxGroups<R>>::broadcast(device, factors);
        let finish_shared = project_shared(device);
        // One step holds one row at B1 and two rows at B2 or B4.
        // Keep the R axis on both parts so output DMA restores row order.
        type Tiles<R> = m![R/(R/({Symbol<Steps<R>>}))];
        type RowsPerTile<R> = m![R%(R/({Symbol<Steps<R>>}))];
        type Cols<Q, H> = m![H % (H / (512 / Q))];
        type Slices<R, H, Q> = m![{RowsPerTile<R>}, Eight/2, H/(H/(512/Q))];
        type Input<R, H> = DmTensor<
            bf16,
            Chips,
            m![2],
            Slices<R, H, Direct<R>>,
            m![{Tiles<R>}=1,{Cols<Direct<R>,H>}],
        >;
        let read = |d: &mut Device, tile: usize| -> RowInput<Direct<R>, H, Single> {
            // SAFETY: consecutive groups of one or two complete rows.
            let rows = unsafe {
                input
                    .view()
                    .reshape::<Chips, m![{Tiles<R>},{RowsPerTile<R>},H]>()
            };
            let x: Input<R, H> = rows
                .tile::<Tiles<R>, 1, m![{Tiles<R>}=1#({Tiles<R>}),{RowsPerTile<R>},H]>(tile)
                .to_dm(&mut d.tdma);
            // SAFETY: each ring receives its source row, repeated for its four experts per cluster.
            unsafe { x.reshape() }
        };
        let mut y = DownOutput::<Direct<R>, Steps<R>, Single, H>::new();
        // Overlap the next gate transfer with this down projection.
        #[unroll]
        for tile in 0..Steps::<R>::SIZE - 1 {
            let x = read(device, tile);
            prepared = self.project_into::<_, _, _, _, true, Steps<R>, _>(
                device,
                &x,
                codes,
                blocks,
                &factors,
                tile,
                prepared,
                &mut y,
                |_| (),
                |d, ()| self.prepare_group(d, codes, blocks, tile + 1),
            );
        }
        let x = read(device, Steps::<R>::SIZE - 1);
        let staged = self.project_into::<_, _, _, _, true, Steps<R>, _>(
            device,
            &x,
            codes,
            blocks,
            &factors,
            Steps::<R>::SIZE - 1,
            prepared,
            &mut y,
            |_| (),
            |d, ()| next(d),
        );
        // SAFETY: each slice holds one contiguous column range per step.
        // Split the rings back into rows and their eight slots.
        let y: DmTensor<
            bf16,
            Chips,
            m![Eight % 2],
            Slices<R, H, Direct<R>>,
            m![{Tiles<R>},{Cols<Direct<R>,H>}],
        > = unsafe { y.reshape() };
        let shared = finish_shared(device);
        (y.to_dm(&mut device.tdma), shared, staged)
    }
    pub(super) fn fill<
        Inputs: AxisName,
        R: AxisName,
        N: AxisName,
        G: AxisName,
        Q: AxisName,
        T,
        A: AxisName,
        U,
        const EARLY: bool,
    >(
        &self,
        device: &mut Device,
        count: &Pairs,
        transfer: &Transfers,
        carry: &mut Option<Gate<Q, H>>,
        source: Source<'_, Inputs, Q, H, R, G, A>,
        output: &mut Rows<H, G, A>,
        project_shared: impl FnOnce(&mut Device) -> U,
        successor: impl FnOnce(&mut Device) -> T,
    ) -> (U, T) {
        const {
            assert!(
                (Q::SIZE == 8 && R::SIZE <= 16)
                    || (Q::SIZE == 16 && matches!(R::SIZE, 8 | 16 | 32 | 64))
            );
            assert!(H::SIZE == 6144 && L::SIZE == 512);
            assert!(N::SIZE * R::SIZE == A::SIZE * G::SIZE);
            assert!(R::SIZE != 8 || (Q::SIZE == 16 && G::SIZE == 8 && N::SIZE == A::SIZE));
        }
        // Decode gathers up to 176 eight-row groups and may use
        // a half-sized final step.
        // Every group has an offset, including the padding in the
        // last octet. Only the factor gather reads every offset.
        let codes = prefix::<MaxGroups<R, Inputs>, _>(&transfer.codes);
        let scales = prefix::<MaxGroups<R, Inputs>, _>(&transfer.scales);
        let order = prefix::<MaxGroups<R, Inputs>, _>(&transfer.factors);
        let factors = self.factors::<Q, _, EARLY>(device, &order);

        // Paired groups occupy the high end of the same sorted rows.
        let position = |tile: usize| {
            if const { R::SIZE > G::SIZE } {
                (N::SIZE / Q::SIZE - 1) - tile
            } else {
                tile
            }
        };
        fn store<Q: AxisName, R: AxisName, H: AxisName, N: AxisName, G: AxisName, A: AxisName>(
            device: &mut Device,
            tile: usize,
            result: DownOutput<Q, Single, R, H>,
            output: &mut Rows<H, G, A>,
        ) {
            // SAFETY: remove the single output step without changing row or column order.
            let result: Rounded<Q, R, H, DownSlices<Q, H>, DownRows<Q, H>> =
                unsafe { result.reshape() };
            let rows: DmTensor<bf16, Chips,C<Q>, m![Q/2,H/384,1#(32/Q)], m![R, H % 384]> = device
                .main
                .begin(result.view())
                .fetch::<m![R, H % (H/(512/Q)) / 16], m![H % 16]>()
                .switch::<m![Q/2,H/384,1#(32/Q)], m![R, H % (H/(512/Q)) / 16, H % 384 / (H/(512/Q))]>(
                    SwitchConfig::CustomBroadcast { ring_size: 32/Q::SIZE },
                )
                .collect::<m![R, H % (H/(512/Q)) / 16, H % 384 / (H/(512/Q))], m![H % 16]>()
                .commit_trim::<m![H % 16]>()
                .commit();
            // SAFETY: this is the same view as the input read above.
            // Distinct steps own disjoint consecutive output groups.
            rows.view().to_hbm_view(
                &mut device.tdma,
                unsafe { output.view_mut().reshape::<Chips, m![N / Q, Q, R, H]>() }
                    .tile::<m![N / Q], 1, m![N/Q=1#{!}(N/Q),Q,R,H]>(tile),
            );
        }
        // Fetch the next gate and input rows during this step's
        // activation and down projection. A final lookahead is safe:
        // at 256 rows, at most floor(2048/17)=120 initial pairs
        // occupy 8 of 9 steps. At 512 rows an expert with k pairs
        // needs at least 32*k - 15 routes. At most (4096+128*15)/32
        // = 188 initial pairs occupy 12 of 13 steps. At 1024 inputs
        // k large groups require at least 64*k - 31 routes. At most
        // (8192+128*31)/64 = 190 groups occupy 12 of 13 steps. Moving tails
        // into vacant slots cannot increase these step counts.
        // The single tails occupy at most 128 groups (8 steps).
        // With 64 prefill rows, each expert needs one route for its
        // first group and 16 more per additional group. This bounds
        // the total at 128 + (64*8-128)/16 = 152 groups (10 steps).
        // Other prefill widths can use up to 240 groups, leaving at
        // least one step for lookahead.
        // Exactly one source supplies rows. Shared inputs live through
        // the loop, while sorted inputs are prefetched with each gate.
        let (sorted, shared_rows, indexed) = match source {
            Source::Sorted(rows) => (Some(rows), None, None),
            Source::Shared(x) => (None, Some(x), None),
            Source::Indexed(x, ids) => (None, None, Some((x, ids))),
        };
        let gather = |d: &mut Device, tile: usize| -> Option<RowInput<Q, H, R>> {
            if let Some((x, ids)) = indexed {
                // SAFETY: these Q consecutive groups are inside the lookup
                // table even on the last lookahead. Its padded entries
                // point at input row zero.
                let step: HbmTensor<i32, Chips, m![Q, R]> = unsafe {
                    ids.view()
                        .reshape::<Chips, m![N / Q, Q, R]>()
                        .tile::<m![N / Q], 1, m![N/Q=1#(N/Q),Q,R]>(position(tile))
                        .reshape::<Chips, m![Q, R]>()
                        .alias()
                };
                Some(
                    x.gather::<m![Inputs], m![H]>()
                        .by_byte_offsets::<m![Q, R]>(&step)
                        .to_dm(&mut d.tdma),
                )
            } else {
                None
            }
        };
        let prepare = |d: &mut Device, tile: usize, start: Option<Gate<Q, H>>| {
            let gate = start.unwrap_or_else(|| self.prepare_group(d, &codes, &scales, tile));
            let x = if indexed.is_some() {
                gather(d, tile)
            } else {
                sorted.map(|sorted| {
                    // SAFETY: split consecutive groups into steps while
                    // preserving all rows and hidden columns of each group.
                    unsafe { sorted.view().reshape::<Chips, m![N / Q, Q, R, H]>() }
                        .tile::<m![N / Q], 1, m![N/Q=1#(N/Q),Q,R,H]>(position(tile))
                        .to_dm(&mut d.tdma)
                })
            };
            (gate, x)
        };
        // A half-sized decode step can free the final eight slots.
        // Compute that octet first, and start the first full gate while
        // finishing its down projection. This leaves the next layer's
        // query transfer under the last full step in both cases.
        let octets = if const { R::SIZE == 8 } {
            let n = count.extent::<m![N / 8]>();
            // A batch of eight may choose just eight unique experts.
            // Execute one full step with the unused groups pointing at
            // expert zero, just as in a partially filled final octet.
            if n < 2 { 2 } else { n }
        } else {
            0
        };
        let first = if const { R::SIZE == 8 } {
            // The wide decode gate always includes up scales. Unwrap
            // them before the join because the device cannot select a
            // Rust enum at runtime.
            let (gs, us, gc) = if octets % 2 != 0 {
                // The full steps use groups [0, 8*(octets-1)).
                // Keep the remaining octet at its original position, so the
                // output gather and the eight-way weighted fold are unchanged.
                let tile = octets - 1;
                let gate = self.prepare_group::<Decode, _>(device, &codes, &scales, tile);
                // SAFETY: only grouped decode takes this branch. Its
                // sorted rows and destination have the same group order.
                let x = unsafe {
                    sorted
                        .expect("decode uses sorted rows")
                        .view()
                        .reshape::<Chips, m![N / Decode, Decode, R, H]>()
                }
                .tile::<m![N / Decode], 1, m![N/Decode=1#(N/Decode),Decode,R,H]>(tile)
                .to_dm(&mut device.tdma);
                let factors = self.factors::<Decode, _, EARLY>(device, &order);
                let mut y = DownOutput::<Decode, Single, R, H>::new();
                let next = self.project_into::<_, _, _, _, EARLY, Single, _>(
                    device,
                    &x,
                    &codes,
                    &scales,
                    &factors,
                    tile,
                    gate,
                    &mut y,
                    |_| (),
                    |d, ()| self.prepare_group::<Q, _>(d, &codes, &scales, 0),
                );
                store::<Decode, R, H, N, G, A>(device, tile, y, output);
                (next.0, next.1.unwrap(), next.2)
            } else {
                let first = self.prepare_group::<Q, _>(device, &codes, &scales, 0);
                (first.0, first.1.unwrap(), first.2)
            };
            Some((gs, Some(us), gc))
        } else {
            // During prompt processing, the larger groups may have
            // already prefetched the first gate of this pass.
            carry.take()
        };
        let mut prepared = prepare(device, 0, first);
        let shared = project_shared(device);
        // At least one full step is guaranteed in decode. During its
        // final full step, read the next query instead of another gate.
        let steps = if const { R::SIZE == 8 } {
            octets / 2
        } else {
            count.extent::<m![N / Q]>()
        };
        let stop = if const { R::SIZE <= 8 } {
            steps - 1
        } else {
            steps
        };
        let project =
            |device: &mut Device, tile: usize, loaded: (Gate<Q, H>, Option<RowInput<Q, H, R>>)| {
                let (gate, rows) = loaded;
                let mut result = DownOutput::<Q, Single, R, H>::new();
                let next = self.project_into::<_, _, _, _, EARLY, Single, _>(
                    device,
                    rows.as_ref().or(shared_rows.as_ref()).unwrap(),
                    &codes,
                    &scales,
                    &factors,
                    tile,
                    gate,
                    &mut result,
                    |d| gather(d, tile + 1),
                    |d, x| {
                        if let Some(v) = x {
                            (self.prepare_group(d, &codes, &scales, tile + 1), Some(v))
                        } else {
                            prepare(d, tile + 1, None)
                        }
                    },
                );
                (result, next)
            };
        if const { R::SIZE == 64 } {
            const {
                assert!(Inputs::SIZE == 1024 && G::SIZE == 32);
            }
            // The long dispatch routes 8,192 assignments to 128 experts.
            // At most 4,096 assignments fit in 32-row tails alone, so
            // there is always at least one step with 64-row groups.
            // Store each completed step during the next gate restore.
            let (mut result, mut loaded) = project(device, 0, prepared);
            for i in 0..stop - 1 {
                store::<Q, R, H, N, G, A>(device, position(i), result, output);
                (result, loaded) = project(device, i + 1, loaded);
            }
            store::<Q, R, H, N, G, A>(device, position(stop - 1), result, output);
            prepared = loaded;
        } else {
            for tile in 0..stop {
                let (result, next) = project(device, tile, prepared);
                store::<Q, R, H, N, G, A>(device, position(tile), result, output);
                prepared = next;
            }
        }
        if const { R::SIZE <= 8 } {
            let (gate, rows) = prepared;
            let mut result = DownOutput::<Q, Single, R, H>::new();
            let query = self.project_into::<_, _, _, _, EARLY, Single, _>(
                device,
                rows.as_ref().or(shared_rows.as_ref()).unwrap(),
                &codes,
                &scales,
                &factors,
                stop,
                gate,
                &mut result,
                |_| (),
                |d, ()| successor(d),
            );
            store::<Q, R, H, N, G, A>(device, position(stop), result, output);

            (shared, query)
        } else {
            if const { R::SIZE > G::SIZE } {
                *carry = Some(prepared.0);
            }
            (shared, successor(device))
        }
    }
}

/// Eight-row groups use the first 192 entries of the transfer table.
/// All other prefixes divide the table into equal-size steps.
fn prefix<Q: AxisName, N: AxisName>(values: &Offsets<N>) -> Tile<Q> {
    if const { Q::SIZE == 192 && N::SIZE == 256 } {
        // SAFETY: name the contiguous selected prefix before dropping
        // the unused tail padding from the view.
        unsafe {
            values
                .view()
                .tile::<m![N], 192, m![N=192#N]>(0)
                .reshape::<Chips, m![Q # N]>()
                .alias()
        }
    } else {
        select::<Q, N>(values, 0)
    }
}

fn select<Q: AxisName, N: AxisName>(values: &Offsets<N>, tile: usize) -> Tile<Q> {
    // SAFETY: each step owns Q consecutive offsets. The planner
    // supplies valid expert IDs for any unused slots in the last step.
    unsafe {
        values
            .view()
            .reshape::<Chips, m![N / Q, Q]>()
            .tile::<m![N / Q], 1, m![N/Q=1#(N/Q),Q]>(tile)
            .alias()
    }
}

// SAFETY: the transfer table contains whole steps. The final
// lookahead is inside its allocation even at the largest row count.
fn append<Q: AxisName, N: AxisName>(
    device: &mut Device,
    table: &mut Offsets<N>,
    first: &Offsets<N>,
    step: usize,
) {
    select::<Q, N>(first, 0).view().to_hbm_view(
        &mut device.tdma,
        unsafe { table.view_mut().reshape::<Chips, m![N / Q, Q]>() }
            .tile::<m![N / Q], 1, m![N/Q=1#{!}(N/Q),Q]>(step),
    );
}
/// The last large step prefetches one gate while its down projection runs.
/// Put the offsets of the first single step in that otherwise unused slot.
/// With no large groups this replaces the initial read instead. Single transfer
/// tables are also valid when empty, using expert zero for padding.
pub(super) fn chain(
    device: &mut Device,
    pair_count: &Pairs,
    pairs: &mut Transfers,
    singles: &Transfers,
) {
    // The lookahead fits even at 1024 tokens, as proved in fill().
    let n = pair_count.extent::<m![LongPairs / Prefill]>();
    append::<Prefill, _>(device, &mut pairs.scales, &singles.scales, n);
    append::<Prefill, _>(device, &mut pairs.codes, &singles.codes, n);
}
fn codes<Q: AxisName, I: AxisName, O: AxisName, S: M, const K: usize, B: M>(
    device: &mut Device,
    bank: &Projection<I, O>,
    ids: &Tile<Q>,
) -> Codes<Q, I, S, K, B> {
    if const { K == 512 } {
        // SAFETY: pack_down interleaves four 192-row bands in three-row
        // strips. With sixteen groups a slice takes one band. Eight groups
        // split that band in half without changing the logical row order.
        const {
            assert!(O::SIZE == 6144 && I::SIZE == 512 && matches!(Q::SIZE, 8 | 16));
        }
        let striped = unsafe {
            bank.codes.view().reshape::<Chips, m![
                E,
                O / 768,
                O % 192 / 96,
                O % 96 / 3,
                O % 768 / 192,
                O % 3,
                I
            ]>()
        };
        let gather = striped
            .gather::<m![E], m![O / 768, O % 192 / 96, O % 96 / 3, O % 768 / 192, O % 3, I]>()
            .by_byte_offsets::<m![Q]>(ids);
        if const { Q::SIZE == 16 } {
            let fragment: DmTensor<
                f4e2m1,
                Chips,
                C<Q>,
                m![Q / 2, O / 768, O % 768 / 192],
                m![O % 192 / 96, O % 96 / 3, O % 3, I],
            > = gather.to_dm(&mut device.tdma);
            unsafe { fragment.reshape() }
        } else {
            let fragment: DmTensor<
                f4e2m1,
                Chips,
                C<Q>,
                m![Q / 2, O / 768, O % 768 / 192, O % 192 / 96],
                m![O % 96 / 3, O % 3, I],
            > = gather.to_dm(&mut device.tdma);
            unsafe { fragment.reshape() }
        }
    } else {
        bank.codes
            .view()
            .gather::<m![E], m![O, I]>()
            .by_byte_offsets::<m![Q]>(ids)
            .to_dm(&mut device.tdma)
    }
}
fn gate_scales<Q: AxisName, H: AxisName>(
    device: &mut Device,
    bank: &Projection<H, L>,
    ids: &Tile<Q>,
) -> Blocks<Q, H, GateSlices<Q, H>, 1536, GateRows<Q>> {
    // SAFETY: pack_scales stored eight-row tiles in input-partition order.
    // Here each slice takes four or eight adjacent row tiles for its partition.
    let scales = unsafe {
        bank.scales
            .view()
            .reshape::<Chips, m![E, L / 8, H / 1536, L % 8, H % 1536 / 16]>()
    };
    scales
        .gather::<m![E], m![L / 8, H / 1536, L % 8, H % 1536 / 16]>()
        .by_byte_offsets::<m![Q]>(ids)
        .to_dm(&mut device.tdma)
}
fn down_scales<Q: AxisName, H: AxisName>(
    device: &mut Device,
    bank: &Projection<L, H>,
    ids: &Tile<Q>,
) -> Blocks<Q, L, DownSlices<Q, H>, 512, DownRows<Q, H>> {
    // SAFETY: down scales are in ordinary row-major order.
    let scales = unsafe { bank.scales.view().reshape::<Chips, m![E, H, L / 16]>() };
    scales
        .gather::<m![E], m![H, L / 16]>()
        .by_byte_offsets::<m![Q]>(ids)
        .to_dm(&mut device.tdma)
}
fn expand<Q: AxisName, I: AxisName, S: M, const K: usize, B: M, N: AxisName, const P: usize>(
    device: &mut Device,
    blocks: &Blocks<Q, I, S, K, B>,
    factors: &Scale<Q, N>,
    tile: usize,
) -> Templates<Q, I, S, K, B> {
    let global = factors.pair::<S, P>(device, tile);
    device
        .sub
        .begin(blocks.view())
        .fetch::<m![{ B }, I % { K } / 256, Terms], m![I / 16 % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ B }, I % { K } / 256, Terms, I / 16 % 16 / 8], m![I / 16 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ B }, I % { K } / 256, Terms, I / 16 % 16 / 4], m![I / 16 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &global)
        .vector_widen_concat::<m![{ B }, I % { K } / 256, Terms, I / 16 % 16 / 8], m![I / 16 % 8]>()
        .vector_final()
        .cast::<bf16, m![I / 16 % 8 # 16]>()
        .commit_trim::<m![I / 16 % 8]>()
        .commit()
}

// Each sixteen-element BF16 lookup packet is reused over two DPE time
// steps. The final scale implements the loader's checked rounding rule.
fn from_templates<Q: AxisName, I: AxisName, S: M, const K: usize, B: M>(
    device: &mut Device,
    codes: &Codes<Q, I, S, K, B>,
    merged: &Templates<Q, I, S, K, B>,
) -> Weight<Q, I, S, K, B> {
    let scale: TrfTensor<
        bf16,
        Chips,
        C<Q>,
        S,
        m![1],
        m![{ B }, I % { K } / 256, Terms, I / 16 % 16],
    > = device
        .sub
        .begin(merged.view())
        .fetch::<m![{ B }, I % { K } / 256, Terms], m![I / 16 % 16]>()
        .collect::<m![{ B }, I % { K } / 256, Terms], m![I / 16 % 16]>()
        .to_trf();
    let values = device
        .main
        .begin(codes.view())
        .fetch::<m![{ B }, I % { K } / 16], m![I % 16]>()
        .fetch_table_lookup::<bf16>()
        .collect::<m![{ B }, I % { K } / 16], m![I % 16]>()
        .contract_outer::<m![{ B }, I % { K } / 16, Terms], m![I % 16], _, _, _>(&scale)
        .contract_packet::<m![I % 16]>()
        .contract_time::<m![{ B }, I % { K } / 16]>()
        .contract_lane::<m![{ B }, I % { K } / 16, I % 16 / 8], m![I % 8]>(LaneMode::Sequential);
    values
        .vector_init()
        .vector_scale(crate::tensor::form::exaone::ROUND_UP)
        .vector_final()
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit()
}

fn register<Q: AxisName, I: AxisName, S: M, const K: usize, B: M>(
    device: &mut Device,
    blocks: &Blocks<Q, I, S, K, B>,
) -> Lookup<Q, I, S, K, B> {
    // At 3072 or 6144 scales per slice the block factors exceed VRF in
    // FP32, so keep each group scale as FP8 in a single TRF lane.

    device
        .sub
        .begin(blocks.view())
        .fetch::<m![{ B }, I % { K } / 512], m![I / 16 % 32]>()
        .collect::<m![{ B }, I % { K } / 512], m![I / 16 % 32]>()
        .to_trf()
}
fn restore<Q: AxisName, I: AxisName, S: M, const K: usize, B: M>(
    device: &mut Device,
    codes: &Codes<Q, I, S, K, B>,
    blocks: &Blocks<Q, I, S, K, B>,
    expanded: Option<&Templates<Q, I, S, K, B>>,
) -> Weight<Q, I, S, K, B> {
    if let Some(pair) = expanded {
        return from_templates::<Q, I, S, K, B>(device, codes, pair);
    }
    let scale = register::<Q, I, S, K, B>(device, blocks);
    // Late rounding applies the reciprocal to the reduced FP32 dot.
    device
        .main
        .begin(codes.view())
        .fetch::<m![{ B }, I % { K } / 16], m![I % 16]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![{ B }, I % { K } / 16], m![I % 16 # 32]>()
        .contract_outer::<m![{ B }, I % { K } / 16], m![I % 16 # 32], _, _, _>(&scale)
        .contract_packet::<m![I % 16]>()
        .contract_time::<m![{ B }, I % { K } / 16]>()
        .contract_lane::<m![{ B }, I % { K } / 16, I % 16 / 8], m![I % 8]>(LaneMode::Sequential)
        .cast::<bf16, m![I % 8 # 16]>()
        .commit_trim::<m![I % 8]>()
        .commit()
}
/// Late rounding applies the reciprocal to the reduced FP32 dot.
/// Fuse that scale and optional gate SiLU into the same vector stream
/// before rounding. Early scaling is already complete in restore().
fn dot<
    Q: AxisName,
    R: AxisName,
    N: AxisName,
    I: AxisName,
    O: AxisName,
    S: M,
    T: M,
    const K: usize,
    B: M,
    const P: usize,
    const EARLY: bool,
>(
    device: &mut Device,
    weight: &Weight<Q, I, S, K, B>,
    input: &Activation<Q, R, I, S, K>,
    scale: &Scale<Q, N>,
    tile: usize,
) -> Rounded<Q, R, O, T, Activated<Q, R>> {
    let mut output = Rounded::<Q, R, O, T, Activated<Q, R>>::new();
    dot_into::<Q, R, N, I, O, S, T, K, B, P, EARLY, Activated<Q, R>, _>(
        device,
        weight,
        input,
        scale,
        tile,
        output.view_mut(),
    );
    output
}
fn dot_into<
    Q: AxisName,
    R: AxisName,
    N: AxisName,
    I: AxisName,
    O: AxisName,
    S: M,
    T: M,
    const K: usize,
    B: M,
    const P: usize,
    const EARLY: bool,
    LocalRows: M,
    V: M,
>(
    device: &mut Device,
    weight: &Weight<Q, I, S, K, B>,
    input: &Activation<Q, R, I, S, K>,
    scale: &Scale<Q, N>,
    tile: usize,
    output: DmTensorViewMut<'_, bf16, Chips, C<Q>, T, V>,
) {
    let global = if const { !EARLY } {
        Some(scale.get::<T, P>(device, tile))
    } else {
        None
    };
    let sums = Contraction::<I, O>::sums::<
        bf16,
        C<Q>,
        S,
        m![{ B }],
        m![I % { K }],
        m![{ Layout<R>::Groups }],
        m![{ Layout<R>::Lanes }],
        Chips,
    >(device, weight, input);
    let sums = sums
        .vector_init()
        .vector_inter_slice_reduce::<T, m![{LocalRows}, { Layout<R>::Groups }]>(
            InterSliceReduceOpF32::Add,
        );
    let values = if let Some(ref global) = global {
        let stream = sums
            .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                m![{LocalRows}, { Layout<R>::Groups }, { Layout<R>::Lanes } # 8 / 4],
                m![{ Layout<R>::Lanes } # 8 % 4],
            >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), global);
        if P == GATE {
            // Mul0 applied the reciprocal. Mul1 finishes the gate.
            stream
                .vector_stash()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul1),
                    BinaryArgMode::Mode10,
                    Stash,
                )
                .vector_widen_concat::<m![{LocalRows},{Layout<R>::Groups}], m![{Layout<R>::Lanes}#8]>()
                .vector_final()
        } else {
            stream
                .vector_widen_concat::<m![{LocalRows},{Layout<R>::Groups}], m![{Layout<R>::Lanes}#8]>()
                .vector_final()
        }
    } else if P == GATE {
        sums.vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{LocalRows}, { Layout<R>::Groups }, { Layout<R>::Lanes }#8/4], m![{ Layout<R>::Lanes }#8%4]>()
            .vector_silu()
            .vector_widen_concat::<m![{LocalRows}, { Layout<R>::Groups }], m![{ Layout<R>::Lanes }#8]>()
            .vector_final()
    } else {
        sums.vector_final()
    };
    Round::rounded::<
        bf16,
        _,
        _,
        _,
        _,
        m![{ Layout<R>::Lanes }],
        m![{LocalRows} / 4, { Layout<R>::Groups }, { Layout<R>::Lanes }],
        m![O % 4],
        _,
    >(values)
    .commit_view(output)
}

fn multiply<Q: AxisName, T: AxisName, R: AxisName>(
    device: &mut Device,
    gate: &Rounded<Q, R, L, Reduced<Q, R>, Activated<Q, R>>,
    up: &Rounded<Q, R, L, Reduced<Q, R>, Activated<Q, R>>,
    out: &mut Rounded<Q, T, L, Reduced<Q, R>, Activated<Q, R>>,
    at: usize,
) {
    const {
        assert!(R::SIZE == Slab::<T>::SIZE);
    }
    type Pack<Q, R> = m![R, {Activated<Q, R>} / 4];
    let up = device
        .sub
        .begin(up.view())
        .fetch::<Pack<Q, R>, m![L % 4]>()
        .fetch_cast::<f32>()
        .collect::<Pack<Q, R>, m![L%4 #8]>()
        .to_vrf::<m![R,{Activated<Q, R>}/4,L%4 #8]>();
    device
        .main
        .begin(gate.view())
        .fetch::<Pack<Q, R>, m![L % 4]>()
        .fetch_cast::<f32>()
        .collect::<Pack<Q, R>, m![L%4 #8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![L % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &up)
        .vector_widen_pad::<m![L%4 #8]>()
        .vector_final()
        .cast::<bf16, m![L%4 #16]>()
        .commit_trim::<m![L % 4]>()
        .commit_view(
            // SAFETY: each slab covers consecutive rows. The caller fills
            // every slab once before the full down projection reads them.
            unsafe {
                out.view_mut()
                    .reshape::<Chips, C<Q>, Reduced<Q, R>, m![{Slabs<T>},R,{Activated<Q, R>}/4,L%4]>()
            }
            .tile::<Slabs<T>, 1, m![{Slabs<T>}=1#{!}({Slabs<T>}),R,{Activated<Q, R>}/4,L%4]>(at),
        );
}
pub(super) fn replicate<H: AxisName, R: AxisName, G: AxisName>(
    device: &mut Device,
    input: &super::Tokens<R, H>,
) -> RowInput<Decode, H, G> {
    const {
        assert!(R::SIZE == G::SIZE);
    }
    let x: DmTensor<bf16, Chips, m![2], m![4, H / 96], m![R, H % 96]> =
        input.to_dm(&mut device.tdma);
    // SAFETY: each cluster has four complete input replicas, one per ring.
    unsafe { x.reshape() }
}
fn broadcast<Q: AxisName, R: AxisName, H: AxisName>(
    device: &mut Device,
    x: &RowInput<Q, H, R>,
    at: usize,
) -> Activation<Q, Slab<R>, H, GateSlices<Q, H>, 1536> {
    type Shape<R> = m![{Slabs<R>},{Symbol<Slab<R>>}];
    // SAFETY: split the consecutive rows into one, two or four TRF loads.
    let groups = unsafe {
        x.view()
            .reshape::<Chips, C<Q>, m![Q / 2, H / (H / (512 / Q))], m![{Shape<R>},H % (H/(512/Q))]>(
            )
    };
    let rows = groups
        .tile::<Slabs<R>, 1, m![{Slabs<R>}=1#({Slabs<R>}),{Symbol<Slab<R>>},H % (H/(512/Q))]>(at);
    type Pass<R> = Layout<Slab<R>>;
    device
        .sub
        .begin(rows)
        .fetch::<m![{ Pass<R>::Lanes }, { Pass<R>::Groups }], m![H % (H/(512/Q))]>()
        .switch::<GateSlices<Q,H>, m![{ Pass<R>::Lanes }, { Pass<R>::Groups }, H % 1536 / (H/(512/Q))]>(
            SwitchConfig::TransposedBroadcast1 {
                slice1: 4,
                slice0:128/Q::SIZE,
            },
        )
        .collect::<m![{ Pass<R>::Lanes }, { Pass<R>::Groups }, H % 1536 / 16], m![H % 16]>()
        .to_trf()
}
