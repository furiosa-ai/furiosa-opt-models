//! Group the routed rows by expert. The rank of a slot within its expert is a scan over
//! one-hot expert IDs, independently for each of 128 experts. No host reads the routes.
#[cfg(feature = "test-support")]
use super::Indices;
use super::balance::{self, Pairs, Transfers};
use super::octet::{
    ExtendedBlocks, ExtendedStorage, LongPairs, LongStorage, PackedPairs, Source, Storage,
};
use super::{Chips, Cluster, E, Eight, NO, Tokens, YES};
use crate::tensor::form::exaone::Experts;
use furiosa_opt_std::prelude::*;

type Output<H, Group, A = Storage> = HbmTensor<bf16, Chips, m![A / 2, A % 2, Group, H]>;
#[cfg(feature = "test-support")]
type Blocks = HbmTensor<i32, Chips, m![E,1 # 2]>;
type Offsets<R> = HbmTensor<i32, Chips, m![R, Eight]>;
type ByExpert = m![E #256];
type Hits<R> = DmTensor<i32, Chips, Cluster, ByExpert, m![R, Eight]>;
type Live<R> = DmTensor<i32, Chips, m![2], m![256], m![R, Eight]>;
type Running<R> = DmTensor<i32, Chips, Cluster, ByExpert, m![R,1#2]>;
type Word = DmTensor<i32, Chips, Cluster, ByExpert, m![1#2]>;

type Work = (Pairs, Transfers);

impl<H: AxisName> Experts<H> {
    /// Reuse all four rows directly or scatter slots into groups of eight for decode
    /// or sixteen rows for prefill. At 128 or 256 inputs, merge groups in pairs.
    /// The 16-row decode and split prefill paths run sixteen groups per step.
    /// The gather reads only the assigned rows of the final padded step.
    pub(crate) fn grouped<R: AxisName, Group: AxisName, T, U, const EARLY: bool>(
        &self,
        device: &mut Device,
        input: &Tokens<R, H>,
        ids: &super::Slots<i32, R>,
        ranks: &HbmTensor<i32, Chips, m![E]>,
        probabilities: &super::Slots<f32, R>,
        project_shared: impl FnOnce(&mut Device) -> U,
        next: impl FnOnce(&mut Device) -> T,
    ) -> (Tokens<R, H>, U, T) {
        const {
            assert!(
                (R::SIZE == 4 && Group::SIZE == 4)
                    || (R::SIZE == 16 && Group::SIZE == 8)
                    || (R::SIZE >= 64
                        && R::SIZE <= 256
                        && R::SIZE.is_multiple_of(16)
                        && Group::SIZE == 16)
            );
        }
        // Each cluster owns 3,072 features. At 16 rows, split each half
        // over four slices so the eight activation copies use 64 slices.
        // Larger inputs keep a complete half-row on each slice.
        type Parts<R> = m![64 / ({ Symbol<crate::tensor::axis::Tile<R, 64>> })];
        type Width<R> = m![3072 / ({ Parts<R> })];
        type Count<R> = m![256 / ({ Parts<R> })];
        type Chunk<R, H> = m![H % ({ Width<R> })];
        type Slices<R, H> = m![R #({Count<R>}), H % 3072 / ({Width<R>})];
        let copies = if const { R::SIZE == 4 } {
            None
        } else {
            // Each cluster loads one half of each row. While the router
            // prepares offsets the sub unit copies that half for all eight
            // choices. Both clusters can then scatter their halves together.
            let x: DmTensor<bf16, Chips, m![H / 3072], Slices<R, H>, m![{ Chunk<R, H> }]> =
                input.to_dm(&mut device.tdma);
            let copies: DmTensor<bf16, Chips, m![H / 3072], Slices<R, H>, m![8, { Chunk<R, H> }]> =
                device
                    .sub
                    .begin(x.view())
                    .fetch::<m![8, { Chunk<R, H> } / 16], m![H % 16]>()
                    .collect::<m![8, { Chunk<R, H> } / 16], m![H % 16]>()
                    .commit_trim::<m![H % 16]>()
                    .commit();
            Some(copies)
        };
        let (offsets, (count, transfer), pairs) = if const { matches!(R::SIZE, 128 | 256) } {
            let (offsets, doubles, singles) = split_dispatch::<R, H>(device, ids, ranks);
            (offsets, singles, Some(doubles))
        } else {
            let (offsets, count, transfer) = compact_dispatch::<R, H>(device, ids, ranks);
            (offsets, (count, transfer), None)
        };
        let mut sorted = Output::<H, Group>::new();
        if let Some(copies) = copies {
            // SAFETY: only name the eight identical copies after their corresponding slot.
            let copies: DmTensor<
                bf16,
                Chips,
                m![H / 3072],
                Slices<R, H>,
                m![Eight, { Chunk<R, H> }],
            > = unsafe { copies.reshape() };
            sorted
                .view_mut()
                .scatter::<m![Storage / 2, Storage % 2, Group], m![H]>()
                .by_byte_offsets::<m![R, Eight]>(offsets.view())
                .from_dm(&mut device.tdma, copies);
        }
        let mut projected = Output::<H, Group>::new();
        let mut carry = None;
        if const { matches!(R::SIZE, 128 | 256) }
            && let Some((n, mut t)) = pairs
        {
            super::octet::chain(device, &n, &mut t, &transfer);
            self.fill::<crate::tensor::axis::Rows<32>, PackedPairs, Group, super::octet::Prefill, _, Storage, _, EARLY>(
                device,
                &n,
                &t,
                &mut carry,
                Source::Sorted(&sorted),
                &mut projected,
                |_| (),
                |_| (),
            );
        }
        // Sixteen-row decode uses the same sixteen-group projection as split
        // prefill, with eight-row inputs and no gate carried from another pass.
        let (shared, staged) = if const { matches!(R::SIZE, 16 | 128 | 256) } {
            self.fill::<Group, Storage, Group, super::octet::Prefill, _, Storage, _, EARLY>(
                device,
                &count,
                &transfer,
                &mut carry,
                Source::Sorted(&sorted),
                &mut projected,
                project_shared,
                next,
            )
        } else {
            let source = if const { R::SIZE == 4 } {
                Source::Shared(super::octet::replicate(device, input))
            } else {
                Source::Sorted(&sorted)
            };
            self.fill::<Group, Storage, Group, super::octet::Decode, _, Storage, _, EARLY>(
                device,
                &count,
                &transfer,
                &mut None,
                source,
                &mut projected,
                project_shared,
                next,
            )
        };
        let selected = projected
            .gather::<m![Storage / 2, Storage % 2, Group], m![H]>()
            .by_byte_offsets::<m![R, Eight]>(&offsets);
        let result = if const { R::SIZE <= 16 } {
            // Split 6,144 features of each row into 256/R chunks so the gather and the
            // weighted reduction use all 256 slices. Each chunk needs the
            // same eight probabilities for its row.
            type S<R, H> = m![R, H / (6144 / (256 / R))];
            let y: DmTensor<bf16, Chips, Cluster, S<R, H>, m![Eight, H % (6144 / (256 / R))]> =
                selected.to_dm(&mut device.tdma);
            let copies: DmTensor<f32, Chips, Cluster, m![R, (256 / R)], m![Eight,1#2]> =
                probabilities.to_dm(&mut device.tdma);
            // SAFETY: name each replica by its feature chunk.
            let weights: DmTensor<f32, Chips, Cluster, S<R, H>, m![Eight,1#2]> =
                unsafe { copies.reshape() };
            fold::<R, H, _, _, m![H % (6144 / (256 / R))]>(device, &y, &weights)
        } else {
            // During prefill each cluster gathers half the features. Both
            // halves use the same eight FP32 probabilities for their row.
            type C<H> = m![H / 3072];
            type S<R> = m![R #256];
            let y: DmTensor<bf16, Chips, C<H>, S<R>, m![Eight, H % 3072]> =
                selected.to_dm(&mut device.tdma);
            let copies: DmTensor<f32, Chips, m![2], S<R>, m![Eight,1#2]> =
                probabilities.to_dm(&mut device.tdma);
            // SAFETY: name the two identical copies by their feature half.
            let weights: DmTensor<f32, Chips, C<H>, S<R>, m![Eight,1#2]> =
                unsafe { copies.reshape() };
            fold::<R, H, _, _, m![H % 3072]>(device, &y, &weights)
        };
        (result, shared, staged)
    }
}

type Probabilities<C, S> = VrfTensor<f32, Chips, C, S, m![Eight,1#8]>;

type Half = crate::tensor::axis::Rows<256>;
type Unit = crate::tensor::axis::Sixteen;

impl<H: AxisName> crate::modules::feedforward::exaone::Routed<H> {
    /// Route all 512 tokens together. A joint prefix scan lets
    /// tokens in either half share an expert's restored weights.
    pub(crate) fn wide_prefill<R: AxisName>(
        &self,
        device: &mut Device,
        rows: &Tokens<R, H>,
    ) -> Tokens<R, H> {
        const {
            assert!(R::SIZE == 512);
        }
        let logits = super::router_input::wide(device, rows, self.router.gate.tensor());
        // SAFETY: map the cluster's consecutive 256 rows to the selector's
        // normal slice order, preserving all 128 scores per token.
        let logits: super::Each<f32, Half, m![2]> = unsafe { logits.reshape() };
        let ranks = &self.router.order.ranks;
        let (selected, weights, ()) = super::select(
            device,
            &logits,
            &self.router.e_score_correction_bias,
            ranks,
            |_| (),
        );
        let (hits, running) = wide_counts(device, &selected, ranks);
        // SAFETY: restore the full row index by combining the cluster
        // and slice bits. Both feature halves need all the selected weights.
        let weights: DmTensor<f32, Chips, m![R / 256], m![R % 256], m![Eight,1#2]> =
            unsafe { weights.reshape() };
        let copies: DmTensor<f32, Chips, m![2], m![R % 256], m![R/256,Eight,1#2]> =
            weights.to_dm(&mut device.tdma);
        self.project_windows::<R, crate::tensor::axis::Rows<32>, LongPairs, LongStorage, false>(
            device, rows, hits, running, copies,
        )
    }

    /// Route two consecutive 512-token windows together. Every token keeps
    /// its original 128 logits and top-eight selection. The joint scan lets
    /// a single restoration cover up to 64 inputs of the same expert.
    pub fn long<R: AxisName>(&self, device: &mut Device, rows: &Tokens<R, H>) -> Tokens<R, H> {
        self.long_with_rounding::<R, false>(device, rows)
    }

    // Batched short prompts use the same coefficient rounding as the
    // existing 128-row path, even when sharing a larger expert dispatch.
    pub(crate) fn long_with_rounding<R: AxisName, const EARLY: bool>(
        &self,
        device: &mut Device,
        rows: &Tokens<R, H>,
    ) -> Tokens<R, H> {
        const {
            assert!(R::SIZE == 1024);
        }
        type Window = crate::tensor::axis::Rows<512>;
        let ranks = &self.router.order.ranks;
        let mut selected = Offsets::<R>::new();
        let mut weights = HbmTensor::<f32, Chips, m![R,Eight,1#2]>::new();
        for i in 0..2 {
            // SAFETY: each alias is a read-only, contiguous 512-row
            // window. The input outlives both calls.
            let window: Tokens<Window, H> = unsafe {
                rows.view()
                    .reshape::<Chips, m![R / 512, Window, H]>()
                    .tile::<m![R / 512], 1, m![R/512=1#2,Window,H]>(i)
                    .reshape::<Chips, m![Window, H]>()
                    .alias()
            };
            let logits = super::router_input::wide(device, &window, self.router.gate.tensor());
            // SAFETY: each cluster has 256 rows in selector order.
            let logits: super::Each<f32, Half, m![2]> = unsafe { logits.reshape() };
            let (ids, probs, ()) = super::select(
                device,
                &logits,
                &self.router.e_score_correction_bias,
                ranks,
                |_| (),
            );
            store_ids(device, &mut selected, &ids, i);
            // SAFETY: combine the cluster and slice bits into one row
            // index. Each iteration writes its own 512-row window.
            let probs: DmTensor<f32, Chips, m![Window / 256], m![Window % 256], m![Eight,1#2]> =
                unsafe { probs.reshape() };
            probs.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    weights
                        .view_mut()
                        .reshape::<Chips, m![R/512,Window,Eight,1#2]>()
                }
                .tile::<m![R / 512], 1, m![R/512=1#{!}2,Window,Eight,1#2]>(i),
            );
        }
        let (hits, running) = long_counts(device, &selected, ranks);
        let copies: DmTensor<f32, Chips, m![2], m![R % 256], m![R/256,Eight,1#2]> =
            weights.to_dm(&mut device.tdma);
        self.project_windows::<R, crate::tensor::axis::Rows<64>, ExtendedBlocks, ExtendedStorage, EARLY>(
            device, rows, hits, running, copies,
        )
    }

    fn project_windows<
        R: AxisName,
        Width: AxisName,
        Blocks: AxisName,
        Capacity: AxisName,
        const EARLY: bool,
    >(
        &self,
        device: &mut Device,
        rows: &Tokens<R, H>,
        hits: Hits<R>,
        running: Running<R>,
        copies: DmTensor<f32, Chips, m![2], m![R % 256], m![R/256,Eight,1#2]>,
    ) -> Tokens<R, H> {
        const {
            assert!(
                (R::SIZE == 512 && Width::SIZE == 32) || (R::SIZE == 1024 && Width::SIZE == 64)
            );
        }
        let ranks = &self.router.order.ranks;
        // SAFETY: complete consecutive 256-row blocks, preserving all columns.
        // Views of the input are read-only and live for this call.
        let half = |i: usize| -> Tokens<Half, H> {
            unsafe {
                rows.view()
                    .reshape::<Chips, m![R / 256, Half, H]>()
                    .tile::<m![R / 256], 1, m![R/256=1#(R/256),Half,H]>(i)
                    .reshape::<Chips, m![Half, H]>()
                    .alias()
            }
        };

        let (offsets, (np, mut tp), (ns, ts)) = split::<R, H>(device, hits, running, ranks);
        super::octet::chain(device, &np, &mut tp, &ts);
        let mut carry = None;

        // SAFETY: offsets are in the same order as the input blocks.
        let indices = |i: usize| -> Offsets<Half> {
            unsafe {
                offsets
                    .view()
                    .reshape::<Chips, m![R / 256, Half, Eight]>()
                    .tile::<m![R / 256], 1, m![R/256=1#(R/256),Half,Eight]>(i)
                    .reshape::<Chips, m![Half, Eight]>()
                    .alias()
            }
        };
        let mut sorted = Output::<H, Unit, Capacity>::new();
        let mut projected = Output::<H, Unit, Capacity>::new();
        let mut scatter = |device: &mut Device, i: usize| {
            let x: DmTensor<bf16, Chips, m![H / 3072], m![Half #256], m![H % 3072]> =
                half(i).to_dm(&mut device.tdma);
            let copies: DmTensor<bf16, Chips, m![H / 3072], m![Half #256], m![8, H % 3072]> =
                device
                    .sub
                    .begin(x.view())
                    .fetch::<m![8, H % 3072 / 16], m![H % 16]>()
                    .collect::<m![8, H % 3072 / 16], m![H % 16]>()
                    .commit_trim::<m![H % 16]>()
                    .commit();
            // SAFETY: name the eight identical hidden rows by their slots.
            let copies: DmTensor<bf16, Chips, m![H / 3072], m![Half #256], m![Eight, H % 3072]> =
                unsafe { copies.reshape() };
            sorted
                .view_mut()
                .scatter::<m![Capacity / 2, Capacity % 2, Unit], m![H]>()
                .by_byte_offsets::<m![Half, Eight]>(indices(i).view())
                .from_dm(&mut device.tdma, copies);
        };
        if const { R::SIZE == 512 } {
            scatter(device, 0);
            scatter(device, 1);
        } else {
            for i in 0..4 {
                scatter(device, i);
            }
        }
        self.experts
            .fill::<Width, Blocks, Unit, super::octet::Prefill, _, Capacity, _, EARLY>(
                device,
                &np,
                &tp,
                &mut carry,
                Source::Sorted(&sorted),
                &mut projected,
                |_| (),
                |_| (),
            );
        self.experts
            .fill::<Unit, Capacity, Unit, super::octet::Prefill, _, Capacity, _, EARLY>(
                device,
                &ns,
                &ts,
                &mut carry,
                Source::Sorted(&sorted),
                &mut projected,
                |_| (),
                |_| (),
            );
        let mut result = Tokens::<R, H>::new();
        let mut put = |device: &mut Device, i: usize| {
            type C<H> = m![H / 3072];
            type S = m![Half #256];
            let y: DmTensor<bf16, Chips, C<H>, S, m![Eight, H % 3072]> = projected
                .gather::<m![Capacity / 2, Capacity % 2, Unit], m![H]>()
                .by_byte_offsets::<m![Half, Eight]>(&indices(i))
                .to_dm(&mut device.tdma);
            // SAFETY: the two feature partitions have identical probabilities.
            // This view selects a consecutive 256-row block in both.
            let weights = unsafe {
                copies
                    .view()
                    .tile::<m![R / 256], 1, m![R/256=1#(R/256),Eight,1#2]>(i)
                    .reshape::<Chips, C<H>, S, m![Eight,1#2]>()
            };
            let weights = register(device, weights);
            reduced::<H, _, _, m![H % 3072]>(device, &y, weights)
                .view()
                .to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: each call writes a separate output block.
                    unsafe { result.view_mut().reshape::<Chips, m![R / 256, Half, H]>() }
                        .tile::<m![R / 256], 1, m![R/256=1#{!}(R/256),Half,H]>(i),
                );
        };
        if const { R::SIZE == 512 } {
            put(device, 0);
            put(device, 1);
        } else {
            for i in 0..4 {
                put(device, i);
            }
        }
        result
    }
}

/// Each active slice owns one expert. The eight choices in each input
/// row form a packet, scanned across rows with one carry per choice.
/// Top-k selects distinct IDs, so at most one lane matches this expert.
/// The sum over the eight carries is therefore the one-based row rank.
fn row_counts<R: AxisName>(
    device: &mut Device,
    ids: &super::Slots<i32, R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Hits<R>, Running<R>) {
    let rows = selected_rows(device, ids);
    scan(device, rows, ranks)
}

fn selected_rows<R: AxisName>(device: &mut Device, ids: &super::Slots<i32, R>) -> Hits<R> {
    let packed = pack(device, ids);
    if const { R::SIZE == 4 || R::SIZE == 128 } {
        // SAFETY: no row changes slice. Only the first R senders in
        // the first 128-slice ring are active.
        let local = unsafe { packed.reshape() };
        broadcast::<R, R>(device, &local)
    } else if const { R::SIZE == 256 } {
        let local = packed.to_dm(&mut device.tdma);
        broadcast::<R, E>(device, &local)
    } else {
        // At 16 rows, the secondary unit replicates inputs for scattering.
        // Keep ID replication independent. Partial prefill widths use the
        // same fallback.
        let table: Offsets<R> = packed.to_hbm(&mut device.tdma);
        let copies: DmTensor<i32, Chips, Cluster, m![1#2,128], m![R, Eight]> =
            table.to_dm(&mut device.tdma);
        // SAFETY: each of the first E slices holds a row-major table.
        unsafe { copies.reshape() }
    }
}

fn pack<R: AxisName, C: M>(
    device: &mut Device,
    ids: &super::Slots<i32, R, C>,
) -> DmTensor<i32, Chips, C, m![R #256], m![Eight]> {
    let packed: DmTensor<i32, Chips, C, m![R #256], m![Eight]> = device
        .main
        .begin(ids.view())
        .fetch::<m![Eight], m![1#2]>()
        .collect::<m![Eight], m![1#8]>()
        .transpose::<m![Eight / 2], m![Eight%2#8]>()
        .commit_trim::<m![Eight % 2]>()
        .commit();
    packed
}
/// A slice broadcasts all the eight-ID packets for its row index
/// modulo 128. The 128 active expert slices each receive the full batch.
fn wide_counts<R: AxisName>(
    device: &mut Device,
    ids: &super::Slots<i32, Half, m![2]>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Hits<R>, Running<R>) {
    const {
        assert!(R::SIZE == 512);
    }
    // SAFETY: name the high row bit by the cluster and the low bits
    // by the slice, preserving the order produced by wide().
    let packed: DmTensor<i32, Chips, m![R / 256], m![R % 256], m![Eight]> =
        unsafe { pack(device, ids).reshape() };
    let local = packed.to_dm(&mut device.tdma);
    let rows = broadcast::<R, E>(device, &local);
    scan(device, rows, ranks)
}

// One packet per row contains all eight selected IDs. Within a
// 128-slice ring each active sender k contributes rows k, k+128, ...
// The switch distributes these packets in input order without an HBM copy.
fn broadcast<R: AxisName, W: AxisName>(
    device: &mut Device,
    local: &DmTensor<i32, Chips, Cluster, m![1#2,R%W #128], m![R / W, Eight]>,
) -> Hits<R> {
    let copies: DmTensor<i32, Chips, Cluster, m![1#2,128], m![R, Eight]> = device
        .sub
        .begin(local.view())
        .fetch::<m![R / W], m![Eight]>()
        .switch::<m![1#2,128], m![R / W, R % W]>(SwitchConfig::CustomBroadcast { ring_size: 128 })
        .collect::<m![R], m![Eight]>()
        .commit_trim::<m![Eight]>()
        .commit();
    // SAFETY: the first E slices contain the same row-major table.
    unsafe { copies.reshape() }
}

fn matches<R: AxisName>(
    device: &mut Device,
    rows: Hits<R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> Hits<R> {
    let rank: Word = ranks.to_dm(&mut device.tdma);
    let rank = device
        .sub
        .begin(rank.view())
        .fetch::<m![1], m![1#2]>()
        .collect::<m![1], m![1#8]>()
        .to_vrf::<m![1#8]>();
    let diff: Hits<R> = device
        .main
        .begin(rows.view())
        .fetch::<m![R], m![Eight]>()
        .collect::<m![R], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &rank)
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    device
        .main
        .begin(diff.view())
        .fetch::<m![R], m![Eight]>()
        .collect::<m![R], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(127),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(YES, -1))
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit()
}

fn scan<R: AxisName>(
    device: &mut Device,
    rows: Hits<R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Hits<R>, Running<R>) {
    let mask = matches(device, rows, ranks);
    // SAFETY: physical order is unchanged. Cumsum needs a valid first
    // and last guard on every physical lane, including inactive slices.
    // The low bit is isolated before either guard is attached. Results
    // outside the first E slices are discarded before the reduction.
    let active: Live<R> = unsafe { mask.reshape() };
    let mut hit: Live<R> = device
        .main
        .begin(active.view())
        .fetch::<m![R], m![Eight]>()
        .collect::<m![R], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 1)
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    fn mark<R: AxisName, const FLAG: i32>(
        device: &mut Device,
        mask: &Live<R>,
        hit: &mut Live<R>,
        row: usize,
    ) {
        device
            .main
            .begin(mask.view().tile::<m![R], 1, m![R=1#R,Eight]>(row))
            .fetch::<m![1], m![Eight]>()
            .collect::<m![1], m![Eight]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 1)
            .vector_logic(LogicBinaryOpI32::BitOr, FLAG)
            .vector_final()
            .commit_trim::<m![Eight]>()
            .commit_view(hit.view_mut().tile::<m![R], 1, m![R=1#{!}R,Eight]>(row));
    }
    // The first packet (2 or 3) starts with zero carry. The last
    // packet (-2 or -1) still reads the previous sum but stops writing.
    mark::<R, 2>(device, &active, &mut hit, 0);
    mark::<R, -2>(device, &active, &mut hit, R::SIZE - 1);
    let last = TagGuard::matches([BitReq::Ignore, BitReq::Zero, BitReq::Ignore, BitReq::Ignore]);
    let prefix: Live<R> = device
        .main
        .begin(hit.view())
        .fetch::<m![R], m![Eight]>()
        .collect::<m![R], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(1),
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 1)
        .vector_cumsum(ClipBinaryOpI32::AddFxpSat, NO, last)
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    // SAFETY: restore the original mapping after the lane-local scan.
    let mask: Hits<R> = unsafe { active.reshape() };
    // SAFETY: the prefix uses the identical physical row and slice order.
    let prefix: Hits<R> = unsafe { prefix.reshape() };
    let running: Running<R> = device
        .main
        .begin(prefix.view())
        .fetch::<m![R], m![Eight]>()
        .collect::<m![R], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Eight / 4], m![Eight % 4]>()
        .vector_intra_slice_reduce::<Eight, m![R], m![1#4]>(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![1#8]>()
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    (mask, running)
}

fn groups<R: AxisName, const LOG: i32>(device: &mut Device, running: &Running<R>) -> Word {
    device
        .main
        .begin(running.view().tile::<m![R], 1, m![R=1#R,1#2]>(R::SIZE - 1))
        .fetch::<m![1], m![1#2]>()
        .collect::<m![1], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, const { (1 << LOG) - 1 })
        .vector_fxp(FxpBinaryOp::ArithRightShift, LOG)
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit()
}

/// A slot has exactly one selected expert. Masking that expert's byte
/// offset and summing across slices yields all eight offsets per row.
fn offsets<R: AxisName, H: AxisName>(
    device: &mut Device,
    mask: &Hits<R>,
    running: &Running<R>,
    start: &Word,
) -> Offsets<R> {
    let start = balance::lane(device, start);
    let shifted: Running<R> = device
        .main
        .begin(running.view())
        .fetch::<m![R], m![1#2]>()
        .collect::<m![R], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &start)
        .vector_fxp(FxpBinaryOp::MulInt, (H::SIZE * 2) as i32)
        .vector_clip(ClipBinaryOpI32::AddFxp, -((H::SIZE * 2) as i32))
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    blend(device, mask, &shifted)
}

fn blend<R: AxisName>(device: &mut Device, mask: &Hits<R>, shifted: &Running<R>) -> Offsets<R> {
    // Each row needs a 32-byte offset vector in the 8 KiB VRF.
    // SAFETY: all 256-row windows are contiguous and keep the same
    // per-expert layout. The output windows are disjoint.
    if const { R::SIZE >= 512 } {
        let mut out = Offsets::<R>::new();
        for i in 0..R::SIZE / 256 {
            let shifted = device
                .sub
                .begin(
                    unsafe {
                        shifted
                            .view()
                            .reshape::<Chips, Cluster, ByExpert, m![R/256,Half,1#2]>()
                    }
                    .tile::<m![R / 256], 1, m![R/256=1#(R/256),Half,1#2]>(i),
                )
                .fetch::<m![Half], m![1#2]>()
                .collect::<m![Half], m![1#8]>()
                .to_vrf::<m![Half,1#8]>();
            let result: DmTensor<i32, Chips, Cluster, m![1#256], m![Half, Eight]> = device
                .main
                .begin(
                    unsafe {
                        mask.view()
                            .reshape::<Chips, Cluster, ByExpert, m![R / 256, Half, Eight]>()
                    }
                    .tile::<m![R / 256], 1, m![R/256=1#(R/256),Half,Eight]>(i),
                )
                .fetch::<m![Half], m![Eight]>()
                .collect::<m![Half], m![Eight]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, &shifted)
                .vector_inter_slice_reduce::<m![1#256], m![Half]>(InterSliceReduceOpI32::AddSat)
                .vector_final()
                .commit_trim::<m![Eight]>()
                .commit();

            result.view().to_hbm_view(
                &mut device.tdma,
                unsafe { out.view_mut().reshape::<Chips, m![R / 256, Half, Eight]>() }
                    .tile::<m![R / 256], 1, m![R/256=1#{!}(R/256),Half,Eight]>(i),
            );
        }
        out
    } else {
        let shifted = device
            .sub
            .begin(shifted.view())
            .fetch::<m![R], m![1#2]>()
            .collect::<m![R], m![1#8]>()
            .to_vrf::<m![R,1#8]>();
        let result: DmTensor<i32, Chips, Cluster, m![1#256], m![R, Eight]> = device
            .main
            .begin(mask.view())
            .fetch::<m![R], m![Eight]>()
            .collect::<m![R], m![Eight]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, &shifted)
            .vector_inter_slice_reduce::<m![1#256], m![R]>(InterSliceReduceOpI32::AddSat)
            .vector_final()
            .commit_trim::<m![Eight]>()
            .commit();

        result.to_hbm(&mut device.tdma)
    }
}

#[cfg(feature = "test-support")]
/// Test the same scan with a full allocation of R rows per expert.
pub fn dispatch<R: AxisName, H: AxisName>(
    device: &mut Device,
    ids: &Indices<R, Eight, Chips>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Offsets<R>, Blocks) {
    let ids = ids.to_dm(&mut device.tdma);
    let (mask, running) = row_counts::<R>(device, &ids, ranks);
    let counts = groups::<R, 4>(device, &running);
    let rank: Word = ranks.to_dm(&mut device.tdma);
    let starts: Word = device
        .main
        .begin(rank.view())
        .fetch::<m![1], m![1#2]>()
        .collect::<m![1], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitXor, 127)
        .vector_fxp(FxpBinaryOp::MulInt, R::SIZE as i32)
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    (
        offsets::<R, H>(device, &mask, &running, &starts),
        counts.to_hbm(&mut device.tdma),
    )
}

/// Four input rows fit in one group for every selected expert. Group
/// occupancy is a single bit, and the output row is always the input
/// position. No per-expert row prefix or input scatter is necessary.
fn direct_dispatch<R: AxisName, H: AxisName>(
    device: &mut Device,
    ids: &super::Slots<i32, R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Offsets<R>, Pairs, Transfers) {
    const {
        assert!(R::SIZE == 4);
    }
    axes![Active = 32];
    let rows = selected_rows(device, ids);
    let mask = matches(device, rows, ranks);
    // SAFETY: flatten the four contiguous packets of eight IDs.
    let flat = unsafe {
        mask.view()
            .reshape::<Chips, Cluster, ByExpert, m![Active]>()
    };
    let counts: Word = device
        .main
        .begin(flat)
        .fetch::<m![Active / 8], m![Active % 8]>()
        .collect::<m![Active / 8], m![Active % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 1)
        .vector_narrow_split::<m![Active / 4], m![Active % 4]>()
        .vector_intra_slice_reduce::<Active, m![1], m![1#4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1#8]>()
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    let (count, transfer, start) = balance::plan::<4>(device, &counts, ranks);
    let mut offsets = Running::<R>::new();
    let mut row = |d: &mut Device, r: usize| {
        d.main
            .begin(start.view())
            .fetch::<m![1], m![1#2]>()
            .collect::<m![1], m![1#8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, r as i32)
            .vector_fxp(FxpBinaryOp::MulInt, (2 * H::SIZE) as i32)
            .vector_final()
            .commit_trim::<m![1#2]>()
            .commit_view(offsets.view_mut().tile::<m![R], 1, m![R=1#{!}R,1#2]>(r));
    };
    // Each row offset is a separate immediate in the vector stream.
    row(device, 0);
    row(device, 1);
    row(device, 2);
    row(device, 3);
    (blend(device, &mask, &offsets), count, transfer)
}

pub(super) fn compact_dispatch<R: AxisName, H: AxisName>(
    device: &mut Device,
    ids: &super::Slots<i32, R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Offsets<R>, Pairs, Transfers) {
    if const { R::SIZE == 4 } {
        return direct_dispatch::<R, H>(device, ids, ranks);
    }
    let (mask, running) = row_counts(device, ids, ranks);
    let (count, transfer, start) = if const { R::SIZE == 16 } {
        let counts = groups::<R, 3>(device, &running);
        balance::plan::<8>(device, &counts, ranks)
    } else {
        let counts = groups::<R, 4>(device, &running);
        balance::plan::<16>(device, &counts, ranks)
    };
    (
        offsets::<R, H>(device, &mask, &running, &start),
        count,
        transfer,
    )
}

/// At 128 or 256 inputs a popular expert can need more than one group.
/// Pair its first 16-row groups, leaving at most one single at its tail.
/// Each pair restores all three weight tiles just once. A tail can
/// take a vacant 32-row slot without another paired projection step.
fn split_dispatch<R: AxisName, H: AxisName>(
    device: &mut Device,
    ids: &super::Slots<i32, R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Offsets<R>, Work, Work) {
    let (mask, prefix) = row_counts(device, ids, ranks);
    split::<R, H>(device, mask, prefix, ranks)
}
fn split<R: AxisName, H: AxisName>(
    device: &mut Device,
    mask: Hits<R>,
    prefix: Running<R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Offsets<R>, Work, Work) {
    let counts = groups::<R, 4>(device, &prefix);
    // g = ceil(routes / 16). For 32-row groups take floor(g/2)
    // with one tail if g is odd. For 64-row groups take floor((g+2)/4)
    // and a tail only if g mod 4 == 1. This avoids restoring a large
    // group's weights for 16 or fewer remaining rows.
    let (large, singles) = if const { R::SIZE == 1024 } {
        let large: Word = device
            .main
            .begin(counts.view())
            .fetch::<m![1], m![1#2]>()
            .collect::<m![1], m![1#8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, 2)
            .vector_fxp(FxpBinaryOp::ArithRightShift, 2)
            .vector_final()
            .commit_trim::<m![1#2]>()
            .commit();
        let total = balance::lane(device, &counts);
        let singles: Word = device
            .main
            .begin(large.view())
            .fetch::<m![1], m![1#2]>()
            .collect::<m![1], m![1#8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::MulInt, -4)
            .vector_fxp(FxpBinaryOp::AddFxp, &total)
            .vector_clip(ClipBinaryOpI32::Max, 0)
            .vector_final()
            .commit_trim::<m![1#2]>()
            .commit();
        (large, singles)
    } else {
        let large: Word = device
            .main
            .begin(counts.view())
            .fetch::<m![1], m![1#2]>()
            .collect::<m![1], m![1#8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::ArithRightShift, 1)
            .vector_final()
            .commit_trim::<m![1#2]>()
            .commit();
        let singles: Word = device
            .main
            .begin(counts.view())
            .fetch::<m![1], m![1#2]>()
            .collect::<m![1], m![1#8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 1)
            .vector_final()
            .commit_trim::<m![1#2]>()
            .commit();
        (large, singles)
    };
    let ((large_count, large_weights, first), (single_count, single_weights, starts), large) =
        if const { R::SIZE == 1024 } {
            balance::split::<64>(device, &large, &singles, ranks)
        } else {
            balance::split::<32>(device, &large, &singles, ranks)
        };
    // Subtracting the large-group span from each one-based rank puts
    // the single tail above zero and all large-group rows at or below it.
    let span: Word = device
        .main
        .begin(large.view())
        .fetch::<m![1], m![1#2]>()
        .collect::<m![1], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(
            FxpBinaryOp::MulInt,
            const { if R::SIZE == 1024 { 64 } else { 32 } },
        )
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    let span = balance::lane(device, &span);
    // Encode large-group row j as j minus storage rows, single j as j + 1.
    // For large-group rows we add back the span subtracted from the rank below.
    let ends: Word = device
        .main
        .begin(first.view())
        .fetch::<m![1], m![1#2]>()
        .collect::<m![1], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &span)
        .vector_clip(
            ClipBinaryOpI32::AddFxp,
            const {
                if R::SIZE == 1024 {
                    -16385
                } else if R::SIZE == 512 {
                    -6657
                } else {
                    -4609
                }
            },
        )
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    let boundary: Running<R> = device
        .main
        .begin(prefix.view())
        .fetch::<m![R], m![1#2]>()
        .collect::<m![R], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &span)
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    let end = balance::lane(device, &ends);
    let start = balance::lane(device, &starts);
    let encoded: Running<R> = device
        .main
        .begin(boundary.view())
        .fetch::<m![R], m![1#2]>()
        .collect::<m![R], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_fxp(FxpBinaryOp::AddFxp, Branched::rf(NO, &end))
        .vector_clip(ClipBinaryOpI32::AddFxp, Branched::rf(YES, &start))
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    // Single groups start at the front. Large groups grow from
    // the back, so they never need the single count. XOR with the negated step size
    // reverses the order of steps without changing rows inside.
    // At most (8*256 + 128*15)/16 = 248 units of 16 rows are live.
    // Padding the singles adds at most 15 units. Padding the
    // pairs adds at most 30. The two regions each occupy a
    // multiple of 16 units, so at most floor((248+15+30)/16)*16 = 288.
    // Filling vacant paired slots leaves the padded pair region unchanged
    // and can only reduce the size of the single region.
    // At 512 inputs there are at most (4096+128*15)/16 = 376 units.
    // For p original pairs and t tails, the padded number of units is
    // 16*(ceil(p/16)+ceil((p+t)/16)) after filling spare pair slots.
    // This is at most floor((376+30)/16)*16 = 400.
    // At 1024 inputs an expert with n routes, k large groups and t tails
    // satisfies n <= 64*k + 16*t <= n + 47 before promoting any tails.
    // Total units <= (8192+128*47)/16 = 888. Padding can add at most
    // 4*15 large-group units and 15 tail units. The combined regions
    // occupy at most floor((888+60+15)/16)*16 = 960 units.
    let packed: Running<R> = device
        .main
        .begin(encoded.view())
        .fetch::<m![R], m![1#2]>()
        .collect::<m![R], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(
            LogicBinaryOpI32::BitXor,
            Branched::imm(YES, const { if R::SIZE == 1024 { -1024 } else { -512 } }),
        )
        .vector_fxp(FxpBinaryOp::AddFxp, Branched::imm(NO, -1))
        .vector_fxp(FxpBinaryOp::MulInt, (H::SIZE * 2) as i32)
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    (
        blend(device, &mask, &packed),
        (large_count, large_weights),
        (single_count, single_weights),
    )
}

/// The gather keeps all eight expert contributions for a feature on one slice.
/// Read the row probabilities once and accumulate in FP32 before BF16 output.
fn fold<R: AxisName, H: AxisName, C: M, S: M, W: M>(
    device: &mut Device,
    y: &DmTensor<bf16, Chips, C, S, m![Eight, { W }]>,
    probabilities: &DmTensor<f32, Chips, C, S, m![Eight,1#2]>,
) -> Tokens<R, H> {
    let weights = register(device, probabilities.view());
    reduced::<H, C, S, W>(device, y, weights).to_hbm(&mut device.tdma)
}

pub(super) fn register<C: M, S: M>(
    device: &mut Device,
    probabilities: DmTensorView<'_, f32, Chips, C, S, m![Eight,1#2]>,
) -> Probabilities<C, S> {
    device
        .sub
        .begin(probabilities)
        .fetch::<m![Eight], m![1 # 2]>()
        .collect::<m![Eight], m![1 # 8]>()
        .to_vrf::<m![Eight,1 # 8]>()
}

pub(super) fn reduced<H: AxisName, C: M, S: M, W: M>(
    device: &mut Device,
    y: &DmTensor<bf16, Chips, C, S, m![Eight, { W }]>,
    p: Probabilities<C, S>,
) -> DmTensor<bf16, Chips, C, S, W> {
    type P<H, W> = m![{ W } / 32, Eight, H % 32 / 8];
    let out: DmTensor<bf16, Chips, C, S, W> = device
        .main
        .begin(y.view())
        .fetch::<P<H, W>, m![H % 8]>()
        .fetch_cast::<f32>()
        .collect::<P<H, W>, m![H % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ W } / 32, Eight, H % 32 / 4], m![H % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &p)
        .vector_intra_slice_reduce::<Eight, m![{ W } / 32, H % 32 / 4], m![H % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![{ W } / 32, H % 32 / 8], m![H % 8]>()
        .vector_final()
        .cast::<bf16, m![H%8 # 16]>()
        .commit_trim::<m![H % 8]>()
        .commit();
    out
}

/// Expose the compact dispatch without running projections in the device test.
#[cfg(feature = "test-support")]
pub fn check_compact<R: AxisName, H: AxisName>(
    device: &mut Device,
    ids: &Indices<R, Eight, Chips>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Offsets<R>, Pairs, HbmTensor<i32, Chips, m![E, Eight % 2]>) {
    let ids: super::Slots<i32, R> = ids.to_dm(&mut device.tdma);
    let (offsets, n, transfers) = compact_dispatch::<R, H>(device, &ids, ranks);
    (offsets, n, factor_table(device, &transfers))
}

#[cfg(feature = "test-support")]
fn factor_table(
    device: &mut Device,
    transfers: &Transfers,
) -> HbmTensor<i32, Chips, m![E, Eight % 2]> {
    // SAFETY: these are all 256 contiguous entries in the same order.
    let packed: DmTensor<i32, Chips, Cluster, m![E #256], m![Eight % 2]> = unsafe {
        transfers
            .factors
            .view()
            .reshape::<Chips, m![E, Eight % 2]>()
    }
    .to_dm(&mut device.tdma);
    packed.to_hbm(&mut device.tdma)
}

#[cfg(feature = "test-support")]
pub fn check_split<R: AxisName, H: AxisName>(
    device: &mut Device,
    ids: &Indices<R, Eight, Chips>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (
    Offsets<R>,
    Pairs,
    Pairs,
    HbmTensor<i32, Chips, m![E, Eight % 2]>,
    HbmTensor<i32, Chips, m![E, Eight % 2]>,
) {
    let (offsets, (nd, td), (ns, ts)) = if const { R::SIZE == 1024 } {
        type Window = crate::tensor::axis::Rows<512>;
        let mut selected = Offsets::<R>::new();
        for i in 0..2 {
            // SAFETY: both windows have 512 complete rows, two segments per window.
            let ids: DmTensor<i32, Chips, m![Window / 256], m![Window % 256], m![Eight,1#2]> =
                unsafe { ids.view().reshape::<Chips, m![R/512,Window,Eight,1#2]>() }
                    .tile::<m![R / 512], 1, m![R/512=1#2,Window,Eight,1#2]>(i)
                    .to_dm(&mut device.tdma);
            // SAFETY: the leading row bit selects the cluster, the rest select the slice.
            let ids: super::Slots<i32, Half, m![2]> = unsafe { ids.reshape() };
            store_ids(device, &mut selected, &ids, i);
        }
        let (hits, running) = long_counts(device, &selected, ranks);
        split::<R, H>(device, hits, running, ranks)
    } else if const { R::SIZE == 512 } {
        let halves: DmTensor<i32, Chips, m![R / 256], m![R % 256], m![Eight,1#2]> =
            ids.to_dm(&mut device.tdma);
        // SAFETY: place consecutive 256-token halves on each cluster.
        let (hits, running) = wide_counts(device, &unsafe { halves.reshape() }, ranks);
        split::<R, H>(device, hits, running, ranks)
    } else {
        let ids: super::Slots<i32, R> = ids.to_dm(&mut device.tdma);
        split_dispatch::<R, H>(device, &ids, ranks)
    };
    (
        offsets,
        nd,
        ns,
        factor_table(device, &td),
        factor_table(device, &ts),
    )
}

/// Append the 512 selected rows to their half of the 1024-token ID table.
fn store_ids<R: AxisName>(
    device: &mut Device,
    selected: &mut Offsets<R>,
    ids: &super::Slots<i32, Half, m![2]>,
    i: usize,
) {
    type Window = crate::tensor::axis::Rows<512>;
    // SAFETY: split consecutive rows into two 512-token windows while
    // preserving the ordered eight selected experts within each row.
    let packed: DmTensor<i32, Chips, m![Window / 256], m![Window % 256], m![Eight]> =
        unsafe { pack(device, ids).reshape() };
    packed.view().to_hbm_view(
        &mut device.tdma,
        unsafe {
            selected
                .view_mut()
                .reshape::<Chips, m![R / 512, Window, Eight]>()
        }
        .tile::<m![R / 512], 1, m![R/512=1#{!}2,Window,Eight]>(i),
    );
}
fn long_counts<R: AxisName>(
    device: &mut Device,
    selected: &Offsets<R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Hits<R>, Running<R>) {
    let local = selected.to_dm(&mut device.tdma);
    let hits = broadcast::<R, E>(device, &local);
    scan(device, hits, ranks)
}
