//! Each step evaluates eight or sixteen routed groups.
//! The low group bit selects a cluster, and higher bits select a ring.
//! Preserve this order for all projections, transfer tables and outputs.
use super::balance::{Pairs, Transfers};
use super::{Chips, E};
use crate::ops::linear::kernel::{Contraction, Rounded as Round};
use crate::ops::vector::Silu as _;
use crate::tensor::axis::{Eight, Single};
use crate::tensor::mapping::Rows as Layout;
use crate::tensor::quant::exaone::{Experts, Local as L, Projection};
use furiosa_opt_std::prelude::*;

// In 16-row units, active rows plus padding occupy at most 288
// slots at 256 inputs. Both 512 and 1,024 inputs use 32-row units.
// The 512-input allocation holds eight large steps. At 1,024 inputs
// the early-rounding schedule needs room for a thirteenth lookahead.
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
    HalfGroup = 32,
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
struct Factor<Q: AxisName, S: M, const P: usize>(VrfTensor<f32, Chips, C<Q>, S, m![1#8]>);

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
    fn get<S: M, const P: usize>(&self, device: &mut Device, tile: usize) -> Factor<Q, S, P> {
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
        Factor(unsafe { v.reshape() })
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
// The long path keeps slices with the same 1536 input columns next to
// one another. This shrinks each activation broadcast from 32 to 8 slices.
// Transpose the FP32 partial dots back to GateSlices before reducing.
type WideSlices<Q, H> = m![Q / 2, H / 1536, L / (L / (128 / Q))];
type WideBlocks<Q, H> = Blocks<Q, H, WideSlices<Q, H>, 1536, GateRows<Q>>;
type WideGate<Q, H> = (
    WideBlocks<Q, H>,
    Codes<Q, H, WideSlices<Q, H>, 1536, GateRows<Q>>,
);
type WidePair<Q, H> = (WideGate<Q, H>, WideGate<Q, H>);
// Only one layout is live between passes. Separate options keep both
// static shapes visible to the device compiler across the runtime loop.
// With late rounding, the 32-row tail uses WideSlices and consumes
// both prefetched matrices. All other tails use GateSlices.
pub(super) type TailGate<Q, H> = (Option<Gate<Q, H>>, Option<WidePair<Q, H>>);
// The final activation slab is still pending at the wide prefill
// loop boundary. Keep its rounded gate and FP32 up sums so that sub
// can reduce them while main restores the packed down weights.
type PendingSlab<Q, H, R> = (
    Rounded<Q, Slab<R>, L, Reduced<Q, Slab<R>>, Activated<Q, Slab<R>>>,
    PartialDot<Q, Slab<R>, H>,
);
type PendingDown<Q, H, R> = (
    Rounded<Q, R, L, Reduced<Q, Slab<R>>, Activated<Q, Slab<R>>>,
    Codes<Q, L, DownSlices<Q, H>, 512, DownRows<Q, H>>,
    Blocks<Q, L, DownSlices<Q, H>, 512, DownRows<Q, H>>,
    WideBlocks<Q, H>,
    PendingSlab<Q, H, R>,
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
        &'a Pairs, // number of short steps
    ),
    Sorted(&'a Rows<H, G, A>),
}
// A gate/up TRF lane bank holds 16 rows at K=1536. The largest
// group reuses the same gate and up weights across six loads.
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

    /// Process the 96-, 64- and 32-row groups as a single stream.
    /// The first group determines the width of a packet of sixteen,
    /// so only the last packet of each width can contain padding.
    pub(super) fn fill_bands<Inputs: AxisName, A: AxisName, G: AxisName, O: AxisName>(
        &self,
        device: &mut Device,
        count: &Pairs,
        transfer: &Transfers,
        x: &super::Tokens<Inputs, H>,
        ids: &HbmTensor<i32, Chips, m![A, G]>,
        output: &mut Rows<H, G, O>,
    ) {
        const {
            assert!(Inputs::SIZE == 1024 && A::SIZE == 672 && G::SIZE == 32 && O::SIZE == 416);
        }
        type R = crate::tensor::axis::Rows<96>;
        type Q = Prefill;
        let codes = &transfer.codes;
        let scales = &transfer.scales;
        let factors = self.factors::<Q, _, false>(device, &transfer.factors);
        // At most 128 short groups in each high field, hence < 2^28.
        // The final lookahead fits the transfer table (224 + 16 <= 256).
        let packed = count.extent::<m![268435456]>();
        let full_groups = packed % 1024;
        let wide_groups = full_groups + (packed / 1024) % 1024;
        let groups = wide_groups + packed / 1048576;
        let steps = (groups + 15) / 16;
        let width = |tile: usize| {
            if tile * 16 < full_groups {
                3usize
            } else if tile * 16 < wide_groups {
                2usize
            } else {
                1usize
            }
        };

        let full_steps = (full_groups + 15) / 16;
        let wide_steps = (wide_groups + 15) / 16;
        // Count the 32-row bands stored before each step. Every
        // step has one, wide steps a second and full steps a third.
        // The sum before rounding is <= (8192 + 128*31)/32 = 380.
        // Rounding all three counts adds <= 45. The final sum is
        // divisible by 16 and thus <= 416, the existing output capacity.
        let position = |tile: usize| {
            tile + (if tile < full_steps { tile } else { full_steps })
                + (if tile < wide_steps { tile } else { wide_steps })
        };
        let read = |d: &mut Device,
                    bank: &Projection<H, L>,
                    step: usize,
                    ready: Option<WideBlocks<Q, H>>|
         -> WideGate<Q, H> {
            let blocks = ready.unwrap_or_else(|| {
                scales_for::<Q, H, WideSlices<Q, H>>(d, bank, &select::<Q, _>(scales, step))
            });
            let packed = self::codes::<Q, H, L, WideSlices<Q, H>, 1536, GateRows<Q>>(
                d,
                bank,
                &select::<Q, _>(codes, step),
            );
            (blocks, packed)
        };

        let first = read(device, &self.gate_proj, 0, None);
        let up = read(device, &self.up_proj, 0, None);
        let run = |device: &mut Device, tile: usize, ready: WidePair<Q, H>| {
            let get_input = |d: &mut Device, k: usize, input: &mut RowInput<Q, H, HalfGroup>| {
                // SAFETY: source_offsets stored three packets per step,
                // each with sixteen contiguous lists of 32 row indices.
                let part: HbmTensor<i32, Chips, m![Q, HalfGroup]> = unsafe {
                    ids.view()
                        .reshape::<Chips, m![A / Q, Q, HalfGroup]>()
                        .tile::<m![A / Q], 1, m![A/Q=1#(A/Q),Q,HalfGroup]>(tile * 3 + k)
                        .reshape::<Chips, m![Q, HalfGroup]>()
                        .alias()
                };
                x.gather::<m![Inputs], m![H]>()
                    .by_byte_offsets::<m![Q, HalfGroup]>(&part)
                    .to_dm_view(&mut d.tdma, input.view_mut());
            };
            self.gate_and_up::<Q, R, _>(
                device,
                get_input,
                codes,
                scales,
                &factors,
                tile,
                ready,
                width(tile),
            )
        };
        let mut finish =
            |device: &mut Device, tile: usize, mid: PendingDown<Q, H, R>, size: usize| {
                let mut result = DownOutput::new();
                let ready = self.finish_long::<Q, R, _, true, _>(
                    device,
                    codes,
                    scales,
                    &factors,
                    tile,
                    mid,
                    &mut result,
                    false,
                    size,
                    |d, blocks| read(d, &self.gate_proj, tile + 1, Some(blocks)),
                );
                store_bands(device, size, position(tile), result, output);
                ready
            };

        let mut mid = run(device, 0, (first, up));
        let last = steps - 1;
        // Keep each output width static in the steady-state loop.
        // Peel the final step to avoid prefetching another projection.
        let full_end = if full_steps < last { full_steps } else { last };
        let wide_end = if wide_steps < last { wide_steps } else { last };
        for i in 0..full_end {
            let pair = finish(device, i, mid, 3);
            mid = run(device, i + 1, pair);
        }
        for j in 0..wide_end - full_end {
            let i = full_end + j;
            let pair = finish(device, i, mid, 2);
            mid = run(device, i + 1, pair);
        }
        for j in 0..last - wide_end {
            let i = wide_end + j;
            let pair = finish(device, i, mid, 1);
            mid = run(device, i + 1, pair);
        }
        let mut result = DownOutput::new();

        self.finish_long::<Q, R, _, false, _>(
            device,
            codes,
            scales,
            &factors,
            last,
            mid,
            &mut result,
            false,
            width(last),
            |_, _| (),
        );
        store_bands(device, width(last), position(last), result, output);
    }

    /// Two 192 KiB restored matrices share each 16-row activation broadcast.
    /// Gather at most 32 rows per expert at a time so both restored
    /// weights fit while the previous result is still being stored.
    fn gate_and_up<Q: AxisName, R: AxisName, N: AxisName>(
        &self,
        device: &mut Device,
        get_input: impl Fn(&mut Device, usize, &mut RowInput<Q, H, HalfGroup>),
        code_offsets: &Offsets<N>,
        scale_offsets: &Offsets<N>,
        factors: &Scale<Q, N>,
        tile: usize,
        ready: WidePair<Q, H>,
        bands: usize,
    ) -> PendingDown<Q, H, R> {
        let codes_at = select(code_offsets, tile);
        let scales_at = select(scale_offsets, tile);
        let ((gate_scale, gate_codes), (up_scale, up_codes)) = ready;
        let gw = restore::<Q, H, WideSlices<Q, H>, 1536, GateRows<Q>>(
            device,
            &gate_codes,
            &gate_scale,
            None,
        );
        // All slabs share the same scale. The last up reduction reads
        // it again in finish_long, on the other side of the loop boundary.
        let global_gate = factors.get::<Reduced<Q, Slab<R>>, GATE>(device, tile);
        let global_up = factors.get::<Reduced<Q, Slab<R>>, UP>(device, tile);
        let uw = restore::<Q, H, WideSlices<Q, H>, 1536, GateRows<Q>>(
            device, &up_codes, &up_scale, None,
        );
        // Restore both matrices before allocating the first 12 KiB
        // input band.
        let mut input = RowInput::<Q, H, HalfGroup>::new();
        get_input(device, 0, &mut input);
        let mut act = Rounded::<Q, R, L, Reduced<Q, Slab<R>>, Activated<Q, Slab<R>>>::new();

        // While main contracts gate, sub finishes the previous up dot.
        // Keep the activation product on sub as well. The up contraction
        // then hides the gate transpose and reduction.
        let mut project_slab = |d: &mut Device,
                                x: &Activation<Q, Slab<R>, H, WideSlices<Q, H>, 1536>,
                                i: usize,
                                prev: Option<PendingSlab<Q, H, R>>| {
            let gate = partial_dot::<Q, Slab<R>, H>(d, &gw, x);
            if let Some((previous_gate, previous_up)) = prev {
                let previous_up = finish_dot::<Q, Slab<R>, H, UP>(d, previous_up, &global_up);
                let up = load_up_slab(d, &previous_up);
                multiply_into(&mut d.sub, &previous_gate, &up, &mut act, i - 1);
            }
            let g = finish_dot::<Q, Slab<R>, H, GATE>(d, gate, &global_gate);
            let up = partial_dot::<Q, Slab<R>, H>(d, &uw, x);
            (g, up)
        };
        // SAFETY: the packed up and down matrices have equal per-slice
        // lengths. All up reads are complete. Overwrite both whole buffers
        // in the down layout before using them again.
        let mut dc: Codes<Q, L, DownSlices<Q, H>, 512, DownRows<Q, H>> =
            unsafe { up_codes.reshape() };
        let mut ds: Blocks<Q, L, DownSlices<Q, H>, 512, DownRows<Q, H>> =
            unsafe { up_scale.reshape() };

        let mut read_down = |device: &mut Device| {
            let bank = &self.down_proj;
            // SAFETY: pack_down writes 192-channel bands in three-row
            // strips. Every slice receives the strips of its own band.
            let striped = unsafe {
                bank.codes.view().reshape::<Chips, m![
                    E,
                    H / 768,
                    H % 192 / 96,
                    H % 96 / 3,
                    H % 768 / 192,
                    H % 3,
                    L
                ]>()
            };
            let target = unsafe {
                dc.view_mut().reshape::<Chips,C<Q>,m![Q / 2, H / 768, H % 768 / 192],m![H % 192 / 96, H % 96 / 3, H % 3, L]>()
            };
            // Issue scales first so that a long code DMA does not stall the
            // next activation broadcast, particularly in the two-slab case.
            // SAFETY: one contiguous scale per 16 down columns.
            unsafe { bank.scales.view().reshape::<Chips, m![E, H, L / 16]>() }
                .gather::<m![E], m![H, L / 16]>()
                .by_byte_offsets::<m![Q]>(&scales_at)
                .to_dm_view(&mut device.tdma, ds.view_mut());
            striped
                .gather::<m![E], m![H / 768, H % 192 / 96, H % 96 / 3, H % 768 / 192, H % 3, L]>()
                .by_byte_offsets::<m![Q]>(&codes_at)
                .to_dm_view(&mut device.tdma, target);
        };

        // A band consists of two 16-row slabs. Fetch the following band
        // after its predecessor has left the input buffer. Use the last
        // band to overlap the down weight DMA with gate and up arithmetic.
        let (g, u) = if const { R::SIZE == 96 } {
            if bands == 1 {
                read_down(device);
            }
            let x = broadcast_for::<Q, R, H, HalfGroup, WideSlices<Q, H>, true>(device, &input, 0);
            let p = project_slab(device, &x, 0, None);
            let x = broadcast_for::<Q, R, H, HalfGroup, WideSlices<Q, H>, true>(device, &input, 1);
            if bands > 1 {
                get_input(device, 1, &mut input);
            }
            let mut pending = project_slab(device, &x, 1, Some(p));
            for k0 in 0..bands - 1 {
                let k = k0 + 1;
                if k + 1 == bands {
                    read_down(device);
                }
                let x =
                    broadcast_for::<Q, R, H, HalfGroup, WideSlices<Q, H>, true>(device, &input, 0);
                let p = project_slab(device, &x, k * 2, Some(pending));
                let x =
                    broadcast_for::<Q, R, H, HalfGroup, WideSlices<Q, H>, true>(device, &input, 1);
                if k + 1 < bands {
                    get_input(device, k + 1, &mut input);
                }
                pending = project_slab(device, &x, k * 2 + 1, Some(p));
            }
            pending
        } else {
            // Use the last two slabs to hide the down matrix transfers.
            let first = if const { R::SIZE == 64 } {
                let x =
                    broadcast_for::<Q, R, H, HalfGroup, WideSlices<Q, H>, true>(device, &input, 0);
                let pending = project_slab(device, &x, 0, None);
                let x =
                    broadcast_for::<Q, R, H, HalfGroup, WideSlices<Q, H>, true>(device, &input, 1);
                // Both slabs now reside in registers or have been consumed.
                get_input(device, 1, &mut input);
                Some(project_slab(device, &x, 1, Some(pending)))
            } else {
                None
            };
            read_down(device);
            let last = R::SIZE / Slab::<R>::SIZE - 1;
            let x = broadcast_for::<Q, R, H, HalfGroup, WideSlices<Q, H>, true>(device, &input, 0);
            let pending = project_slab(device, &x, last - 1, first);
            let x = broadcast_for::<Q, R, H, HalfGroup, WideSlices<Q, H>, true>(device, &input, 1);
            project_slab(device, &x, last, Some(pending))
        };
        let next_scales = scales_for::<Q, H, WideSlices<Q, H>>(
            device,
            &self.gate_proj,
            &select::<Q, _>(scale_offsets, tile + 1),
        );
        (act, dc, ds, next_scales, (g, u))
    }
    /// Issue the gate read before restoring down. Delay the up read until
    /// the first down dot has been issued, so the first activation broadcast
    /// does not have to wait for the gate transfer to complete. The last
    /// gate of a large-group pass is the first gate of the shorter groups.
    fn finish_long<Q: AxisName, R: AxisName, N: AxisName, const PREFETCH: bool, Next>(
        &self,
        device: &mut Device,
        code_offsets: &Offsets<N>,
        scale_offsets: &Offsets<N>,
        factors: &Scale<Q, N>,
        tile: usize,
        mid: PendingDown<Q, H, R>,
        result: &mut DownOutput<Q, Single, R, H>,
        has_tail: bool,
        bands: usize,
        advance: impl FnOnce(&mut Device, WideBlocks<Q, H>) -> Next,
    ) -> (Next, WideGate<Q, H>) {
        let (mut act, dc, ds, next_scales, (g, u)) = mid;
        let gate = advance(device, next_scales);
        // Cast the down coefficients at commit so the Cast Engine is
        // available to round the final up slab during the restore.
        let dw =
            restore_late::<Q, L, DownSlices<Q, H>, 512, DownRows<Q, H>, true>(device, &dc, &ds);
        let global_up = factors.get::<Reduced<Q, Slab<R>>, UP>(device, tile);
        let u = finish_dot::<Q, Slab<R>, H, UP>(device, u, &global_up);
        // Finish the product on sub so main can start the first down dot
        // immediately after restoring the coefficients.
        let up = load_up_slab(device, &u);
        multiply_into(&mut device.sub, &g, &up, &mut act, bands * 2 - 1);
        // SAFETY: the reverse of gate_and_up's scratch buffer reshape.
        // The next wide step, including the first 32-row tail, uses
        // this buffer. Discard it after the last 32-row step.
        let mut up_codes: Codes<Q, H, WideSlices<Q, H>, 1536, GateRows<Q>> =
            unsafe { dc.reshape() };
        let mut up_scale: Blocks<Q, H, WideSlices<Q, H>, 1536, GateRows<Q>> =
            unsafe { ds.reshape() };
        let mut load_up = |device: &mut Device| {
            let bank = &self.up_proj;
            // SAFETY: pack_scales groups eight rows by input partition.
            let blocks = unsafe {
                bank.scales
                    .view()
                    .reshape::<Chips, m![E, L / 8, H / 1536, L % 8, H % 1536 / 16]>()
            };
            blocks
                .gather::<m![E], m![L / 8, H / 1536, L % 8, H % 1536 / 16]>()
                .by_byte_offsets::<m![Q]>(&select::<Q, _>(scale_offsets, tile + 1))
                .to_dm_view(&mut device.tdma, up_scale.view_mut());
            bank.codes
                .view()
                .gather::<m![E], m![L, H]>()
                .by_byte_offsets::<m![Q]>(&select::<Q, _>(code_offsets, tile + 1))
                .to_dm_view(&mut device.tdma, up_codes.view_mut());
        };
        Self::down_into::<Q, R, N, Single, false>(
            device,
            act,
            &dw,
            factors,
            tile,
            result,
            bands,
            |d, i| {
                // At the end of the 64-row pass, chain() appended
                // offsets for the first tail. Its gate and up projections
                // have the same layout as the preceding wide steps.
                if (PREFETCH || has_tail) && i == 0 {
                    load_up(d);
                }
            },
        );
        (gate, (up_scale, up_codes))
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
        // In full steps of eight-row groups, a pending up read can delay
        // the down scale DMA. Issue the first broadcast before that DMA
        // so that the gate dot can start as soon as the weights are ready.
        let mut pending_scales = if const { EARLY && !(Q::SIZE == 16 && R::SIZE == 8) } {
            Some(down_scale(device))
        } else {
            None
        };
        // Sixteen groups leave room for one restored matrix at a time.
        // Finish both gate slabs before allocating the up projection.
        let (early, second, tail, pending) = if const { Q::SIZE == 16 } {
            let x = broadcast(device, input, 0);
            if const { EARLY && R::SIZE == 8 } {
                pending_scales = Some(down_scale(device));
            }
            let first = gate(device, &x);
            // A wide group can still be reading up codes at the end
            // of the first gate dot. Queue the next broadcast first.
            // At 32 rows, use the last gate dot to hide the down read.
            // At 64 rows, two further slabs can hide the whole read.
            let mut dc = if const { R::SIZE == 64 || (R::SIZE == 32 && !EARLY) } {
                None
            } else {
                Some(down_code(device))
            };
            let second = if const { R::SIZE >= 32 } {
                let x = broadcast(device, input, 1);
                if const { R::SIZE == 32 && !EARLY } {
                    dc = Some(down_code(device));
                }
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

        Self::down_into::<Q, R, N, Y, EARLY>(device, act, &dw, factors, tile, result, 1, |_, _| ());
        prepared
    }
    fn down_into<Q: AxisName, R: AxisName, N: AxisName, Y: AxisName, const EARLY: bool>(
        device: &mut Device,
        act: Rounded<Q, R, L, Reduced<Q, Slab<R>>, Activated<Q, Slab<R>>>,
        dw: &Weight<Q, L, DownSlices<Q, H>, 512, DownRows<Q, H>>,
        factors: &Scale<Q, N>,
        tile: usize,
        result: &mut DownOutput<Q, Y, R, H>,
        bands: usize,
        mut prefetch: impl FnMut(&mut Device, usize),
    ) {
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
        let mut project = |device: &mut Device, i: usize| {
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
            >(device, dw, &ax, factors, tile, target);
            prefetch(device, i);
        };
        if const { R::SIZE == 96 } {
            for i in 0..bands {
                project(device, i);
            }
        } else {
            #[unroll]
            for i in 0..R::SIZE / Band::<R>::SIZE {
                project(device, i);
            }
        }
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
        carry: &mut Option<TailGate<Q, H>>,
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
        // occupy 8 of 9 steps. With 64-row groups, k initial pairs
        // require at least 64*k - 31 routes per expert. At 1,024 inputs
        // (8192+128*31)/64 = 190 pairs fit in 12 of 13 steps. At 512
        // inputs (4096+128*31)/64 = 126 pairs can fill all eight steps.
        // The wide path only looks ahead in the 256-entry weight tables,
        // never in the input indices. Promoting tails fills vacant slots
        // or guarantees the first step when no pairs are available.
        // Split r pairs only if the padding of pairs + tails covers r.
        // Then tails + 2r <= round_up(tails + r, 16) <= 144 (nine steps).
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
            Source::Indexed(x, ids, tail) => (None, None, Some((x, ids, tail))),
        };
        let group_ids = |ids: &HbmTensor<i32, Chips, m![A, G]>, tile: usize| {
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
            step
        };
        let gather = |d: &mut Device, tile: usize| -> Option<RowInput<Q, H, R>> {
            if let Some((x, ids, _)) = indexed {
                let step = group_ids(ids, tile);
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
        let (regular_gate, wide_gate) = carry.take().unwrap_or((None, None));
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
            regular_gate
        };
        if const { matches!(R::SIZE, 32 | 64) && Inputs::SIZE >= 512 && !EARLY } {
            const {
                assert!(Q::SIZE == 16);
            }
            let shared = project_shared(device);
            // fit_long always schedules a large first step. The
            // 32-row tail can be empty at either input width.
            let steps = count.extent::<m![N / Q]>();
            if const { R::SIZE == G::SIZE } {
                if steps == 0 {
                    return (shared, successor(device));
                }
            }
            let (x, ids, tail) = indexed.expect("long prefill requires indexed rows");
            let read = |d: &mut Device,
                        bank: &Projection<H, L>,
                        step: usize,
                        ready: Option<WideBlocks<Q, H>>|
             -> WideGate<Q, H> {
                let blocks = ready.unwrap_or_else(|| {
                    scales_for::<Q, H, WideSlices<Q, H>>(d, bank, &select::<Q, _>(&scales, step))
                });
                let packed = self::codes::<Q, H, L, WideSlices<Q, H>, 1536, GateRows<Q>>(
                    d,
                    bank,
                    &select::<Q, _>(&codes, step),
                );
                (blocks, packed)
            };
            let (first, up) = if const { R::SIZE > G::SIZE } {
                (
                    read(device, &self.gate_proj, 0, None),
                    read(device, &self.up_proj, 0, None),
                )
            } else {
                wide_gate.unwrap()
            };

            let run = |device: &mut Device, tile: usize, ready: WidePair<Q, H>| {
                let get_input =
                    |d: &mut Device, k: usize, input: &mut RowInput<Q, H, HalfGroup>| {
                        let part: HbmTensor<i32, Chips, m![Q, HalfGroup]> = if const { R::SIZE == 32 }
                        {
                            // SAFETY: each group already supplies exactly one half.
                            unsafe { group_ids(ids, tile).reshape() }
                        } else {
                            const {
                                assert!(R::SIZE == 64 && G::SIZE == 32 && A::SIZE == 2 * N::SIZE);
                            }
                            // SAFETY: source_offsets stored two contiguous packets
                            // of sixteen 32-row halves per step, in step order.
                            unsafe {
                                ids.view()
                                    .reshape::<Chips, m![A / Q, Q, HalfGroup]>()
                                    .tile::<m![A / Q], 1, m![A/Q=1#(A/Q),Q,HalfGroup]>(
                                        position(tile) * 2 + k,
                                    )
                                    .reshape::<Chips, m![Q, HalfGroup]>()
                                    .alias()
                            }
                        };
                        x.gather::<m![Inputs], m![H]>()
                            .by_byte_offsets::<m![Q, HalfGroup]>(&part)
                            .to_dm_view(&mut d.tdma, input.view_mut());
                    };
                self.gate_and_up::<Q, R, _>(
                    device,
                    get_input,
                    &codes,
                    &scales,
                    &factors,
                    tile,
                    ready,
                    R::SIZE / 32,
                )
            };
            let mut finish = |device: &mut Device, tile: usize, mid: PendingDown<Q, H, R>| {
                let mut result = DownOutput::new();
                let ready = self.finish_long::<Q, R, _, true, _>(
                    device,
                    &codes,
                    &scales,
                    &factors,
                    tile,
                    mid,
                    &mut result,
                    false,
                    R::SIZE / 32,
                    |d, blocks| read(d, &self.gate_proj, tile + 1, Some(blocks)),
                );
                store::<Q, R, H, N, G, A>(device, position(tile), result, output);
                ready
            };
            let mut mid = run(device, 0, (first, up));
            for i in 0..steps - 1 {
                let next = finish(device, i, mid);
                mid = run(device, i + 1, next);
            }
            let mut result = DownOutput::new();
            let has_tail = R::SIZE == 64 && tail.extent::<m![A / Q]>() != 0;
            let (wide, up) = self.finish_long::<Q, R, _, false, _>(
                device,
                &codes,
                &scales,
                &factors,
                steps - 1,
                mid,
                &mut result,
                has_tail,
                R::SIZE / 32,
                |d, blocks| {
                    if const { R::SIZE == 64 } {
                        let mut packed = DmTensor::new();
                        if has_tail {
                            packed = self::codes::<Q, H, L, WideSlices<Q, H>, 1536, GateRows<Q>>(
                                d,
                                &self.gate_proj,
                                &select::<Q, _>(&codes, steps),
                            );
                        }
                        Some((blocks, packed))
                    } else {
                        None
                    }
                },
            );
            store::<Q, R, H, N, G, A>(device, position(steps - 1), result, output);
            if const { R::SIZE > G::SIZE } {
                *carry = Some((None, wide.map(|gate| (gate, up))));
            }
            return (shared, successor(device));
        }
        // Decode always has a full step. Prefill can assign every
        // row to a large group and leave the final pass empty.
        let steps = if const { R::SIZE == 8 } {
            octets / 2
        } else {
            count.extent::<m![N / Q]>()
        };
        if const { R::SIZE == G::SIZE && !EARLY } {
            if steps == 0 {
                return (project_shared(device), successor(device));
            }
        }
        let mut prepared = prepare(device, 0, first);
        let shared = project_shared(device);
        // The final pass has no next gate. In decode this leaves
        // room for the query transfer of the following layer.
        let stop = if const { R::SIZE <= 8 || (!EARLY && R::SIZE == G::SIZE) } {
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
        if const { R::SIZE == 64 && EARLY } {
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
        if const { R::SIZE <= 8 || (!EARLY && R::SIZE == G::SIZE) } {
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
                *carry = Some((Some(prepared.0), None));
            }
            (shared, successor(device))
        }
    }
}

type ProductPackets<Q, R> = m![R, {Activated<Q, R>} / 4];
type UpSlab<Q, R> = VrfTensor<f32, Chips, C<Q>, Reduced<Q, R>, m![R,{Activated<Q,R>}/4,L%4#8]>;
type DotTime<Q, R> = m![{GateRows<Q>},{Layout<R>::Groups}];
type DotPayload<R> = m![{Layout<R>::Lanes}];
type DotCells<Q, R> = m![{DotTime<Q,R>},{DotPayload<R>}];
type PartialDot<Q, R, H> = DmTensor<f32, Chips, C<Q>, WideSlices<Q, H>, DotCells<Q, R>>;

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
/// During its down projection, the last large step prefetches the next
/// gate. The wide late-rounding path also prefetches the up weights.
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
    scales_for::<Q, H, GateSlices<Q, H>>(device, bank, ids)
}
fn scales_for<Q: AxisName, H: AxisName, S: M>(
    device: &mut Device,
    bank: &Projection<H, L>,
    ids: &Tile<Q>,
) -> Blocks<Q, H, S, 1536, GateRows<Q>> {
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
        .vector_scale(crate::tensor::quant::exaone::ROUND_UP)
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
    restore_late::<Q, I, S, K, B, false>(device, codes, blocks)
}
fn restore_late<Q: AxisName, I: AxisName, S: M, const K: usize, B: M, const AT_COMMIT: bool>(
    device: &mut Device,
    codes: &Codes<Q, I, S, K, B>,
    blocks: &Blocks<Q, I, S, K, B>,
) -> Weight<Q, I, S, K, B> {
    let scale = register::<Q, I, S, K, B>(device, blocks);
    // Late rounding applies the reciprocal to the reduced FP32 dot.
    let values = device
        .main
        .begin(codes.view())
        .fetch::<m![{ B }, I % { K } / 16], m![I % 16]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![{ B }, I % { K } / 16], m![I % 16 # 32]>()
        .contract_outer::<m![{ B }, I % { K } / 16], m![I % 16 # 32], _, _, _>(&scale)
        .contract_packet::<m![I % 16]>()
        .contract_time::<m![{ B }, I % { K } / 16]>()
        .contract_lane::<m![{ B }, I % { K } / 16, I % 16 / 8], m![I % 8]>(LaneMode::Sequential);
    if const { AT_COMMIT } {
        values
            .commit_trim::<m![I % 8]>()
            .commit_cast::<bf16>()
            .commit()
    } else {
        values
            .cast::<bf16, m![I % 8 # 16]>()
            .commit_trim::<m![I % 8]>()
            .commit()
    }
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
        scale_dot::<{ Tu::Main }, Q, R, T, LocalRows, P>(sums, global)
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

// Both main and sub paths use this identical post-reduction sequence.
fn scale_dot<'l, const UNIT: Tu, Q: AxisName, R: AxisName, T: M, LocalRows: M, const P: usize>(
    sums: VectorInterSliceReduceTensor<
        'l,
        UNIT,
        f32,
        Chips,
        C<Q>,
        T,
        m![{LocalRows},{Layout<R>::Groups}],
        m![{Layout<R>::Lanes}#8],
        { stage::VeOrder::InterFirst },
    >,
    global: &Factor<Q, T, P>,
) -> VectorFinalTensor<
    'l,
    UNIT,
    f32,
    Chips,
    C<Q>,
    T,
    m![{LocalRows},{Layout<R>::Groups}],
    m![{Layout<R>::Lanes}#8],
> {
    let stream = sums
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{LocalRows}, { Layout<R>::Groups }, { Layout<R>::Lanes } # 8 / 4],
            m![{ Layout<R>::Lanes } # 8 % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &global.0);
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
}
fn multiply<Q: AxisName, T: AxisName, R: AxisName>(
    device: &mut Device,
    gate: &Rounded<Q, R, L, Reduced<Q, R>, Activated<Q, R>>,
    up: &Rounded<Q, R, L, Reduced<Q, R>, Activated<Q, R>>,
    out: &mut Rounded<Q, T, L, Reduced<Q, R>, Activated<Q, R>>,
    at: usize,
) {
    let up = load_up_slab(device, up);
    multiply_into(&mut device.main, gate, &up, out, at);
}
fn load_up_slab<Q: AxisName, R: AxisName>(
    device: &mut Device,
    up: &Rounded<Q, R, L, Reduced<Q, R>, Activated<Q, R>>,
) -> UpSlab<Q, R> {
    device
        .sub
        .begin(up.view())
        .fetch::<ProductPackets<Q, R>, m![L % 4]>()
        .fetch_cast::<f32>()
        .collect::<ProductPackets<Q, R>, m![L%4 #8]>()
        .to_vrf::<m![R,{Activated<Q, R>}/4,L%4 #8]>()
}
fn multiply_into<const UNIT: Tu, Q: AxisName, T: AxisName, R: AxisName>(
    unit: &mut TuContext<UNIT>,
    gate: &Rounded<Q, R, L, Reduced<Q, R>, Activated<Q, R>>,
    up: &UpSlab<Q, R>,
    out: &mut Rounded<Q, T, L, Reduced<Q, R>, Activated<Q, R>>,
    at: usize,
) {
    const {
        assert!(R::SIZE == Slab::<T>::SIZE);
    }
    unit
        .begin(gate.view())
        .fetch::<ProductPackets<Q, R>, m![L % 4]>()
        .fetch_cast::<f32>()
        .collect::<ProductPackets<Q, R>, m![L%4 #8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![L % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), up)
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
    broadcast_for::<Q, R, H, R, GateSlices<Q, H>, false>(device, x, at)
}
fn broadcast_for<Q: AxisName, R: AxisName, H: AxisName, A: AxisName, S: M, const WIDE: bool>(
    device: &mut Device,
    x: &RowInput<Q, H, A>,
    at: usize,
) -> Activation<Q, Slab<R>, H, S, 1536> {
    const {
        assert!(Slab::<A>::SIZE == Slab::<R>::SIZE);
    }
    type Shape<R, A> = m![{Slabs<A>},{Symbol<Slab<R>>}];
    // SAFETY: split the consecutive rows into one, two or four TRF loads.
    let groups = unsafe {
        x.view()
            .reshape::<Chips, C<Q>, m![Q / 2, H / (H / (512 / Q))], m![{Shape<R, A>},H % (H/(512/Q))]>(
            )
    };
    let rows = groups
        .tile::<Slabs<A>, 1, m![{Slabs<A>}=1#({Slabs<A>}),{Symbol<Slab<R>>},H % (H/(512/Q))]>(at);
    type Pass<R> = Layout<Slab<R>>;
    device
        .sub
        .begin(rows)
        .fetch::<m![{ Pass<R>::Lanes }, { Pass<R>::Groups }], m![H % (H / (512 / Q))]>()
        .switch::<S, m![{ Pass<R>::Lanes }, { Pass<R>::Groups }, H % 1536 / (H/(512/Q))]>(
            if const { WIDE } {
                SwitchConfig::CustomBroadcast {
                    ring_size: 128 / Q::SIZE,
                }
            } else {
                SwitchConfig::TransposedBroadcast1 {
                    slice1: 4,
                    slice0: 128 / Q::SIZE,
                }
            },
        )
        .collect::<m![{ Pass<R>::Lanes }, { Pass<R>::Groups }, H % 1536 / 16], m![H % 16]>()
        .to_trf()
}

// Keep each 16-row slab's 64 FP32 output channels in input-partition
// order until the other context can transpose and reduce them.
fn partial_dot<Q: AxisName, R: AxisName, H: AxisName>(
    d: &mut Device,
    w: &Weight<Q, H, WideSlices<Q, H>, 1536, GateRows<Q>>,
    x: &Activation<Q, R, H, WideSlices<Q, H>, 1536>,
) -> PartialDot<Q, R, H> {
    Contraction::<H, L>::sums::<
        bf16,
        C<Q>,
        WideSlices<Q, H>,
        GateRows<Q>,
        m![H % 1536],
        m![{Layout<R>::Groups}],
        m![{Layout<R>::Lanes}],
        Chips,
    >(d, w, x)
    .commit_trim::<DotPayload<R>>()
    .commit()
}
// Put the four input partitions back together in the same order as
// dot_into. Apply the reciprocal and, for the gate, SiLU before rounding.
fn finish_dot<Q: AxisName, R: AxisName, H: AxisName, const P: usize>(
    d: &mut Device,
    y: PartialDot<Q, R, H>,
    global: &Factor<Q, Reduced<Q, R>, P>,
) -> Rounded<Q, R, L, Reduced<Q, R>, Activated<Q, R>> {
    let sums = d
        .sub
        .begin(y.view())
        .fetch::<DotTime<Q, R>, DotPayload<R>>()
        .switch::<GateSlices<Q, H>, DotTime<Q, R>>(SwitchConfig::Transpose {
            slice1: 4,
            slice0: 128 / Q::SIZE,
        })
        .collect::<DotTime<Q, R>, m![{Layout<R>::Lanes}#8]>()
        .vector_init()
        .vector_inter_slice_reduce::<Reduced<Q, R>, m![{Activated<Q,R>},{Layout<R>::Groups}]>(
            InterSliceReduceOpF32::Add,
        );
    let y = scale_dot::<{ Tu::Sub }, Q, R, Reduced<Q, R>, Activated<Q, R>, P>(sums, global);
    y.cast::<bf16, m![{Layout<R>::Lanes}#16]>()
        .transpose::<m![{Activated<Q,R>}/4,{Layout<R>::Groups},{Layout<R>::Lanes}], m![L%4 #16]>()
        .commit_trim::<m![L % 4]>()
        .commit()
}

fn store_bands<H: AxisName, G: AxisName, O: AxisName>(
    device: &mut Device,
    bands: usize,
    at: usize,
    result: DownOutput<Prefill, Single, crate::tensor::axis::Rows<96>, H>,
    output: &mut Rows<H, G, O>,
) {
    type Q = Prefill;
    type R = crate::tensor::axis::Rows<96>;
    // SAFETY: remove the singleton step. Only the initialized prefix
    // of bands*32 rows is read by store_prefix.
    let result: Rounded<Q, R, H, DownSlices<Q, H>, DownRows<Q, H>> = unsafe { result.reshape() };
    if bands == 3 {
        store_prefix::<H, G, O, 96, 3>(device, at, &result, output);
    } else if bands == 2 {
        store_prefix::<H, G, O, 64, 2>(device, at, &result, output);
    } else {
        store_prefix::<H, G, O, 32, 1>(device, at, &result, output);
    }
}
fn store_prefix<H: AxisName, G: AxisName, O: AxisName, const W: usize, const B: usize>(
    device: &mut Device,
    tile: usize,
    result: &Rounded<
        Prefill,
        crate::tensor::axis::Rows<96>,
        H,
        DownSlices<Prefill, H>,
        DownRows<Prefill, H>,
    >,
    output: &mut Rows<H, G, O>,
) {
    type Q = Prefill;
    type R = crate::tensor::axis::Rows<96>;
    const {
        assert!(W == B * 32 && G::SIZE == 32 && O::SIZE == LongStorage::SIZE);
    }
    let rows: DmTensor<bf16, Chips, C<Q>, m![Q/2,H/384,1#(32/Q)], m![R = { W }, H % 384]> = device
        .main
        .begin(result.view().tile::<m![R], W, m![R={W}#R,H%(H/(512/Q))]>(0))
        .fetch::<m![R = { W }, H % (H / (512 / Q)) / 16], m![H % 16]>()
        .switch::<m![Q/2,H/384,1#(32/Q)], m![
            R = { W },
            H % (H / (512 / Q)) / 16,
            H % 384 / (H / (512 / Q))
        ]>(SwitchConfig::CustomBroadcast {
            ring_size: 32 / Q::SIZE,
        })
        .collect::<m![
            R = { W },
            H % (H / (512 / Q)) / 16,
            H % 384 / (H / (512 / Q))
        ], m![H % 16]>()
        .commit_trim::<m![H % 16]>()
        .commit();
    // SAFETY: rename the contiguous W-row prefix to its actual size.
    type Band<const W: usize> = crate::tensor::axis::Rows<W>;
    let rows: DmTensor<bf16, Chips, C<Q>, m![Q/2,H/384,1#(32/Q)], m![{Symbol<Band<W>>},H%384]> =
        unsafe { rows.reshape() };
    // SAFETY: the destination tile spans B packets of 16*32 rows.
    // Regroup them as 16 consecutive lists of W rows, retaining the
    // outer stride. fill_bands assigns each step a disjoint interval.
    rows.view().to_hbm_view(&mut device.tdma, unsafe {
        output
            .view_mut()
            .reshape::<Chips, m![LongStorage / Q, Q, G, H]>()
            .tile::<m![LongStorage / Q], B, m![LongStorage/Q={B}#{!}(LongStorage/Q),Q,G,H]>(tile)
            .reshape::<Chips, m![(Q,{Symbol<Band<W>>}/32)#{!}LongStorage,{Symbol<Band<W>>}%32,H]>()
    });
}
