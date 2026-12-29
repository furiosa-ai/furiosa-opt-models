//! Group the routed rows by expert. The rank of a slot within its expert is a scan over
//! one-hot expert IDs, independently for each of 128 experts. No host reads the routes.
#[cfg(test)]
use super::Indices;
use super::balance::{self, Pairs, Transfers};
use super::octet::{LongPairs, LongStorage, PackedPairs, Source, Storage};
use super::{Chips, Cluster, E, Eight, NO, Tokens, YES};
use crate::tensor::quant::exaone::Experts;
use furiosa_opt_std::prelude::*;

type Output<H, Group, A = Storage> = HbmTensor<bf16, Chips, m![A / 2, A % 2, Group, H]>;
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
    /// From eight rows on, each full projection step handles sixteen groups.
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
                    || (matches!(R::SIZE, 8 | 16 | 32 | 64) && Group::SIZE == 8)
                    || (matches!(R::SIZE, 64 | 128 | 256) && Group::SIZE == 16)
            );
        }
        // Use all 256 slices to scatter eight slots per row. Each cluster
        // owns 3072 features. Up to 32 rows, DMA replicates each feature
        // chunk into eight slices. With more rows, each slice emits 2, 4
        // or 8 copies of the same 3072 values.
        type Batch<R> = crate::tensor::axis::Tile<R, 32>;
        type Width<R> = m![3072 / (32 / ({ Symbol<Batch<R>> }))];
        type PerSlice<R> = m![R / ({ Symbol<Batch<R>> })];
        type Chunk<R, H> = m![H % ({Width<R>})];
        type Copies<R> = m![8 % ({PerSlice<R>})];
        type Slices<R, H> = m![R, 8 / ({PerSlice<R>}), H % 3072 / ({Width<R>})];
        let copies = if const { R::SIZE == 4 } {
            None
        } else {
            let copies: DmTensor<
                bf16,
                Chips,
                m![H / 3072],
                Slices<R, H>,
                m![{Copies<R>}, {Chunk<R,H>}],
            > = if const { R::SIZE <= 32 } {
                input.to_dm(&mut device.tdma)
            } else {
                let x: DmTensor<bf16, Chips, m![H / 3072], Slices<R, H>, m![{Chunk<R,H>}]> =
                    input.to_dm(&mut device.tdma);
                device
                    .sub
                    .begin(x.view())
                    .fetch::<m![{Copies<R>}, {Chunk<R,H>} / 16], m![H % 16]>()
                    .collect::<m![{Copies<R>}, {Chunk<R,H>} / 16], m![H % 16]>()
                    .commit_trim::<m![H % 16]>()
                    .commit()
            };
            Some(copies)
        };
        let (offsets, (count, transfer), pairs) = if const { matches!(R::SIZE, 128 | 256) } {
            let (offsets, doubles, singles) = split_dispatch::<R, H>(device, ids, ranks);
            (offsets, singles, Some(doubles))
        } else {
            let (offsets, count, transfer) = compact_dispatch::<R, H, Group>(device, ids, ranks);
            (offsets, (count, transfer), None)
        };
        let mut sorted = Output::<H, Group>::new();
        if let Some(copies) = copies {
            // SAFETY: name each identical copy by its slot, in row-major order.
            let copies: DmTensor<
                bf16,
                Chips,
                m![H / 3072],
                m![R, Eight / ({PerSlice<R>}), H % 3072 / ({Width<R>})],
                m![Eight % ({PerSlice<R>}), {Chunk<R,H>}],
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
            self.fill::<R, crate::tensor::axis::Rows<32>, PackedPairs, Group, super::octet::Prefill, _, Storage, _, EARLY>(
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
        // Grouped decode uses the same sixteen-group projection as split
        // prefill, with no gate carried from another pass.
        let (shared, staged) = if const { matches!(R::SIZE, 8 | 16 | 32 | 64 | 128 | 256) } {
            self.fill::<R, Group, Storage, Group, super::octet::Prefill, _, Storage, _, EARLY>(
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
            self.fill::<R, Group, Storage, Group, super::octet::Decode, _, Storage, _, EARLY>(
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
type Copies<R> = DmTensor<f32, Chips, m![2], m![R % 256], m![R/256,Eight,1#2]>;
type Block<H> = DmTensor<bf16, Chips, m![H / 3072], m![Half #256], m![H % 3072]>;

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
        let x = rows.to_dm(&mut device.tdma);
        let gate = self.router.gate.tensor().to_dm(&mut device.tdma);
        let logits = super::router_input::wide::<R, H>(device, &x, &gate);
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
        self.project_windows::<R, WindowPairs, WindowStorage, false>(
            device, rows, hits, running, copies,
        )
    }

    /// Route two consecutive 512-token windows together. Every token keeps
    /// its original 128 logits and top-eight selection. The joint scan lets
    /// a single restoration cover up to 96 inputs of the same expert.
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
        let mut selected = IdBlocks::<R>::new();
        let mut copies = DmTensor::<f32, Chips, m![2], m![R % 256], m![R/256,Eight,1#2]>::new();
        let read = |device: &mut Device, i: usize| {
            // SAFETY: each alias is a read-only, contiguous 512-row
            // window. The input outlives both calls.
            let window: Tokens<Window, H> = unsafe {
                rows.view()
                    .reshape::<Chips, m![R / 512, Window, H]>()
                    .tile::<m![R / 512], 1, m![R/512=1#2,Window,H]>(i)
                    .reshape::<Chips, m![Window, H]>()
                    .alias()
            };
            window.to_dm(&mut device.tdma)
        };
        let first = read(device, 0);
        // Both windows use the same gate matrix, bias and tie-breaking order.
        let gate = self.router.gate.tensor().to_dm(&mut device.tdma);
        let bias = super::row_table(device, &self.router.e_score_correction_bias);
        let order = super::row_table(device, ranks);
        type Logits = DmTensor<f32, Chips, m![Window / 256], m![Window % 256], m![E]>;
        let mut route = |device: &mut Device, logits: Logits, i: usize| {
            // SAFETY: each cluster has 256 rows in selector order.
            let logits: super::Each<f32, Half, m![2]> = unsafe { logits.reshape() };
            let (ids, probs, ()) = super::select_resident(device, &logits, &bias, &order, |_| ());
            store_ids(device, &mut selected, &ids, i);
            // SAFETY: split the window's row index over clusters and slices.
            // Both feature halves use all probabilities. Fill their slice-local
            // copies here to avoid a padded round trip through HBM.
            let probs: DmTensor<f32, Chips, m![R % 512 / 256], m![R % 256], m![Eight,1#2]> =
                unsafe { probs.reshape() };
            probs.view().to_dm_view(
                &mut device.tdma,
                copies
                    .view_mut()
                    .tile::<m![R / 512], 1, m![R/512=1#{!}2,R%512/256,Eight,1#2]>(i),
            );
        };
        let logits = super::router_input::wide::<Window, H>(device, &first, &gate);
        // Transfer the second window while the first selects its
        // experts. Both windows still contribute to a single scan.
        let second = read(device, 1);
        route(device, logits, 0);
        let logits = super::router_input::wide::<Window, H>(device, &second, &gate);
        route(device, logits, 1);
        let (hits, running) = long_counts(device, &selected, ranks);
        self.project_windows::<R, LongPairs, LongStorage, EARLY>(
            device, rows, hits, running, copies,
        )
    }

    /// Each rank selects experts for its own 256 normalized rows. Only the
    /// top-eight IDs and probabilities need to reach the other routers.
    /// All ranks retain the same selection order and global prefix scan.
    pub(crate) fn sharded_prefill<R: AxisName, Q: AxisName>(
        &self,
        device: &mut Device,
        local: &Tokens<Q, H>,
        rows: &Tokens<R, H>,
        shared: &Tokens<R, H>,
        prior: &Tokens<Q, H>,
    ) -> Tokens<Q, H> {
        use crate::ops::collective::ReduceScatter;
        use crate::ops::pointwise::add::{Add, Term};
        const {
            assert!(R::SIZE == 1024 && Q::SIZE == 256 && H::SIZE == 6144);
        }
        let (ids, probabilities, ()) = self.router.route(device, local, None, |_| ());
        let ids = pack(device, &ids);
        // SAFETY: the chip ID is the high two bits of the row number.
        // Each local slice holds one row of eight selected slots.
        let ids = unsafe {
            ids.view()
                .reshape::<m![R / 256], Cluster, m![R % 256], m![Eight]>()
        };
        let packed = pack(device, &probabilities);
        let mut selected =
            DmTensor::<i32, m![4], Cluster, m![1#2,R%E #128], m![R / E, Eight]>::new();
        ids.to_dm_view(&mut device.tdma, selected.view_mut());
        // SAFETY: every chip now has the complete table in router order.
        let selected: IdBlocks<R> = unsafe { selected.reshape() };
        // Pack eight FP32 values per row into contiguous HBM. Keeping
        // the table in DM would consume space needed for expert weights.
        let mut stored = HbmTensor::<f32, m![4], m![{ Chips }, Q, Eight]>::new();
        packed
            .view()
            .to_hbm_view(&mut device.tdma, stored.view_mut());
        // SAFETY: each chip contributed a contiguous quarter of the rows.
        let copies: HbmTensor<f32, Chips, m![R / 256, R % 256, Eight]> =
            unsafe { stored.reshape() };
        let (hits, running) = long_counts(device, &selected, &self.router.order.ranks);

        // Keep the routed block in DM and add the corresponding local
        // shared output while the next projected gather is in flight.
        let combined = self.visit_windows::<R, LongPairs, LongStorage, false, _>(
            device,
            rows,
            hits,
            running,
            |device| {
                // Both feature halves use all four sets of probabilities.
                let x: DmTensor<f32, Chips, m![2], m![R % 256], m![R / 256, Eight]> =
                    copies.to_dm(&mut device.tdma);
                let weights = device
                    .sub
                    .begin(x.view())
                    .fetch::<m![R / 256, Eight / 8, 1], m![Eight % 8]>()
                    .collect::<m![R / 256, Eight / 8, 1], m![Eight % 8]>()
                    .transpose::<m![R / 256, Eight], m![1#8]>()
                    .commit_trim::<m![1#2]>()
                    .commit();
                let combined = DmTensor::<
                    bf16,
                    Chips,
                    m![H / 3072],
                    m![Half #256],
                    m![R / 256, H % 3072],
                >::new();
                (weights, combined)
            },
            |device, combined, i, routed| {
                // SAFETY: view the four adjacent owners in row-major order.
                let local: Block<H> =
                    unsafe { shared.view().reshape::<Chips, m![R / 256, Half, H]>() }
                        .tile::<m![R / 256], 1, m![R/256=1#(R/256),Half,H]>(i)
                        .to_dm(&mut device.tdma);
                Add::of::<m![H % 3072 / 16], m![H % 16 / 8], m![H % 8], Term, _, _, _, _>(
                    device,
                    (&routed, &local),
                )
                .commit_view(
                    combined
                        .view_mut()
                        .tile::<m![R / 256], 1, m![R/256=1#{!}(R/256),H%3072]>(i),
                );
            },
        );
        ReduceScatter::<R>::expert_bands(device, prior, combined)
    }

    fn project_windows<R: AxisName, PairSlots: AxisName, A: AxisName, const EARLY: bool>(
        &self,
        device: &mut Device,
        rows: &Tokens<R, H>,
        hits: Hits<R>,
        running: Running<R>,
        copies: Copies<R>,
    ) -> Tokens<R, H> {
        self.visit_windows::<R, PairSlots, A, EARLY, _>(
            device,
            rows,
            hits,
            running,
            |_| (copies, Tokens::<R, H>::new()),
            |device, result, i, block| {
                block.view().to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: each call writes a separate output block.
                    unsafe { result.view_mut().reshape::<Chips, m![R / 256, Half, H]>() }
                        .tile::<m![R / 256], 1, m![R/256=1#{!}(R/256),Half,H]>(i),
                );
            },
        )
    }

    // Allocate the output after the last expert projection so the
    // restored weights and the output never compete for DM.
    fn visit_windows<R: AxisName, PairSlots: AxisName, A: AxisName, const EARLY: bool, T>(
        &self,
        device: &mut Device,
        rows: &Tokens<R, H>,
        hits: Hits<R>,
        running: Running<R>,
        prepare: impl FnOnce(&mut Device) -> (Copies<R>, T),
        mut emit: impl FnMut(&mut Device, &mut T, usize, Block<H>),
    ) -> T {
        type Width = crate::tensor::axis::Rows<64>;
        const {
            assert!(PairSlots::SIZE * 2 == A::SIZE);
            assert!(matches!((R::SIZE, A::SIZE), (512, 256) | (1024, 416)));
        }
        let ranks = &self.router.order.ranks;
        let mut projected = Output::<H, Unit, A>::new();
        type Slots<H> = DmTensor<bf16, Chips, m![H / 3072], m![Half #256], m![Eight, H % 3072]>;

        let offsets = if const { R::SIZE == 1024 && !EARLY } {
            let (offsets, count, transfers) = dispatch_bands::<R, H>(device, hits, running, ranks);
            let (_, bands) = source_offsets::<R, H, BandStorage, false, 3>(device, ranks, &offsets);
            self.experts.fill_bands::<R, BandStorage, Unit, A>(
                device,
                &count,
                &transfers,
                rows,
                &bands.unwrap(),
                &mut projected,
            );
            compact_outputs(device, &offsets, &count)
        } else {
            let (offsets, (np, mut tp), (ns, ts)) = split::<R, H>(device, hits, running, ranks);
            super::octet::chain(device, &np, &mut tp, &ts);
            let mut carry = None;

            let (lookup, halves) = source_offsets::<R, H, A, EARLY, 2>(device, ranks, &offsets);
            let lookup = lookup.unwrap();
            let pair_offsets = if const { !EARLY } {
                halves
                    .as_ref()
                    .expect("wide gather requires half-major offsets")
            } else {
                &lookup
            };
            self.experts
                .fill::<R, Width, PairSlots, Unit, super::octet::Prefill, _, A, _, EARLY>(
                    device,
                    &np,
                    &tp,
                    &mut carry,
                    Source::Indexed(rows, pair_offsets, &ns),
                    &mut projected,
                    |_| (),
                    |_| (),
                );
            self.experts
                .fill::<R, Unit, A, Unit, super::octet::Prefill, _, A, _, EARLY>(
                    device,
                    &ns,
                    &ts,
                    &mut carry,
                    Source::Indexed(rows, &lookup, &ns),
                    &mut projected,
                    |_| (),
                    |_| (),
                );
            offsets
        };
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
        let (copies, mut output) = prepare(device);
        let get = |device: &mut Device, i: usize| -> Slots<H> {
            projected
                .gather::<m![A / 2, A % 2, Unit], m![H]>()
                .by_byte_offsets::<m![Half, Eight]>(&indices(i))
                .to_dm(&mut device.tdma)
        };
        let mut put = |device: &mut Device, i: usize, y: Slots<H>| {
            type C<H> = m![H / 3072];
            type S = m![Half #256];
            // SAFETY: the two feature partitions have identical probabilities.
            // This view selects a consecutive 256-row block in both.
            let weights = unsafe {
                copies
                    .view()
                    .tile::<m![R / 256], 1, m![R/256=1#(R/256),Eight,1#2]>(i)
                    .reshape::<Chips, C<H>, S, m![Eight,1#2]>()
            };
            let weights = register(device, weights);
            let value = reduced::<H, _, _, m![H % 3072]>(device, &y, weights);
            emit(device, &mut output, i, value);
        };
        // Keep the next gather queued during each reduction.
        let mut pending = get(device, 0);
        #[unroll]
        for i in 0..R::SIZE / 256 - 1 {
            let next = get(device, i + 1);
            put(device, i, pending);
            pending = next;
        }
        put(device, R::SIZE / 256 - 1, pending);
        output
    }
}

// Each of 128 senders needs one packet per 128 input rows.
// Keep both selector windows in the slice layout read by broadcast().
type IdBlocks<R> = DmTensor<i32, Chips, Cluster, m![1#2,R%E #128], m![R / E, Eight]>;

// Scatter a whole aligned 256-byte record to avoid partial HBM writes.
// Only the first word is needed for the subsequent indexed read.
axes![
    BandStorage = 672,
    Record = 64,
    WindowPairs = 128,
    WindowStorage = 256
];
type Unit = crate::tensor::axis::Rows<32>;
type SourceOffsets<A> = HbmTensor<i32, Chips, m![A, Unit]>;

#[cfg(test)]
mod tests {
    use super::{Chips, E, Eight};
    use crate::tensor::axis::Rows as Width;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![Hidden = 6144];
    type TestRows = Width<128>;
    type Long = Width<1024>;
    type Slots = HbmTensor<i32, Chips, m![Long, Eight]>;

    async fn replicated<D: MaterializableScalar, V: M>(
        device: &mut Device,
        values: &[D],
    ) -> HbmTensor<D, Chips, V> {
        HostTensor::<D, m![{ Chips }, { V }]>::from_vec(values.repeat(4))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    #[device(chip = 4)]
    fn place_compact<R: AxisName>(
        device: &mut Device,
        ids: &HbmTensor<i32, Chips, m![R,Eight,1 # 2]>,
        ranks: &HbmTensor<i32, Chips, m![E]>,
    ) -> (
        HbmTensor<i32, Chips, m![R, Eight]>,
        HbmTensor<i32, Chips, m![1]>,
        HbmTensor<i32, Chips, m![E, Eight % 2]>,
    ) {
        super::check_compact::<R, Hidden>(device, ids, ranks)
    }

    /// Check every DMA offset against a serial prefix sum, including the first and last slots.
    /// Expert zero receives all rows. Other experts cross the 16-row boundary and some are unused.
    #[tokio::test(flavor = "current_thread")]
    async fn grouped_dispatch_matches_serial_prefix() {
        let mut device = crate::tests::open(place_compact.topology());
        let ranks = replicated(&mut device, &(0..E::SIZE as i32).rev().collect::<Vec<_>>()).await;
        let mut seen = [0; E::SIZE];
        let mut input = Vec::new();
        let mut expected = Vec::new();
        for r in 0..TestRows::SIZE {
            for (k, expert) in [0, 1, 7, 15, 24, 65, 122, 127].into_iter().enumerate() {
                let e = if k == 0 || r % 3 == 0 {
                    expert
                } else {
                    (k + r * 19) % 31 + 1
                };
                input.extend([e as i32, 0]); // HBM route slots are padded to two words.
                expected.push(((e * TestRows::SIZE + seen[e]) * Hidden::SIZE * 2) as i32);
                seen[e] += 1;
            }
        }
        let ids = replicated(&mut device, &input).await;
        let groups = seen.map(|n| n.div_ceil(16) as i32);
        check_offsets::<TestRows>(&mut device, &ids, &ranks, &expected, &groups, 16).await;
    }

    /// Pin one expert to cover every row. Cycle through every possible
    /// occupancy of the last step, including a full transfer table.
    #[tokio::test(flavor = "current_thread")]
    async fn decode_dispatch_matches_serial_prefix() {
        use crate::tensor::axis::Rows;
        let mut device = crate::tests::open(place_compact.topology());
        let ranks = replicated(&mut device, &(0..E::SIZE as i32).rev().collect::<Vec<_>>()).await;
        decode_offsets::<Rows<4>>(&mut device, &ranks, 4).await;
        decode_offsets::<Rows<8>>(&mut device, &ranks, 8).await;
        decode_offsets::<Rows<16>>(&mut device, &ranks, 8).await;
        wide_offsets::<Rows<32>>(&mut device, &ranks).await;
        wide_offsets::<Rows<64>>(&mut device, &ranks).await;
    }

    /// Exercise the fewest groups, all experts evenly occupied, and the
    /// largest possible number of groups with only eight experts repeated.
    async fn wide_offsets<R: AxisName>(device: &mut Device, ranks: &HbmTensor<i32, Chips, m![E]>) {
        for distinct in [1, R::SIZE, 16] {
            let mut seen = [0; E::SIZE];
            let mut input = Vec::new();
            let mut expected = Vec::new();
            for r in 0..R::SIZE {
                let bank = if r < distinct { r % 16 } else { 0 };
                for k in 0..Eight::SIZE {
                    let e = bank * Eight::SIZE + k;
                    input.extend([e as i32, 0]);
                    expected.push(((e * R::SIZE + seen[e]) * Hidden::SIZE * 2) as i32);
                    seen[e] += 1;
                }
            }
            let groups = seen.map(|n| n.div_ceil(8) as i32);
            let ids = replicated(device, &input).await;
            check_offsets::<R>(device, &ids, ranks, &expected, &groups, 8).await;
        }
    }

    async fn decode_offsets<R: AxisName>(
        device: &mut Device,
        ranks: &HbmTensor<i32, Chips, m![E]>,
        width: usize,
    ) {
        let slots = R::SIZE * Eight::SIZE;
        let step = if width == 8 { 16 } else { 8 };
        for (spread, pin) in [7, 13, 25, 127]
            .into_iter()
            .map(|n| (n, true))
            .chain((slots + 1 - step..=slots).map(|n| (n, false)))
        {
            let mut seen = [0; E::SIZE];
            let mut input = Vec::new();
            let mut expected = Vec::new();
            for r in 0..R::SIZE {
                for k in 0..Eight::SIZE {
                    let e = if !pin {
                        (r * Eight::SIZE + k) % spread
                    } else if k == 0 {
                        0
                    } else {
                        1 + (r * 9 + k - 1) % spread
                    };
                    input.extend([e as i32, 0]);
                    // At width four every expert evaluates all rows in place.
                    let lane = if width == 4 { r } else { seen[e] };
                    expected.push(((e * R::SIZE + lane) * Hidden::SIZE * 2) as i32);
                    seen[e] += 1;
                }
            }
            let groups = seen.map(|n| n.div_ceil(width) as i32);
            if !pin {
                assert_eq!(groups.iter().sum::<i32>() as usize, spread);
            }
            let ids = replicated(device, &input).await;
            check_offsets::<R>(device, &ids, ranks, &expected, &groups, width).await;
        }
    }

    /// Occupied slabs are packed by expert with one reciprocal offset per
    /// group. Unused tail slots must not index outside the expert bank.
    async fn check_offsets<R: AxisName>(
        device: &mut Device,
        ids: &HbmTensor<i32, Chips, m![R,Eight,1#2]>,
        ranks: &HbmTensor<i32, Chips, m![E]>,
        expected: &[i32],
        groups: &[i32; E::SIZE],
        width: usize,
    ) {
        let (compact, iterations, factors) = launch(place_compact, (&mut *device, ids, ranks))
            .await
            .unwrap();
        let compact = compact
            .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let iterations = iterations
            .to_host::<m![{ Chips }, 1]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let factors = factors
            .to_host::<m![{ Chips }, E, Eight % 2]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let mut starts = [0; E::SIZE];
        let mut ordered = Vec::new();
        for (e, n) in groups.iter().enumerate() {
            starts[e] = ordered.len() * width;
            ordered.extend(std::iter::repeat_n((e * 32) as i32, *n as usize));
        }
        for chip in 0..4 {
            let step = if width == 16 { 16 } else { 8 };
            assert_eq!(iterations[chip], ordered.len().div_ceil(step) as i32);
            assert!(
                factors[chip * 256 + ordered.len()..(chip + 1) * 256]
                    .iter()
                    .all(|offset| *offset == 0)
            );
            assert_eq!(&factors[chip * 256..chip * 256 + ordered.len()], &ordered);
            for (slot, &offset) in expected.iter().enumerate() {
                let row = offset as usize / (Hidden::SIZE * 2);
                let packed = starts[row / R::SIZE] + row % R::SIZE;
                assert_eq!(
                    compact[chip * expected.len() + slot],
                    (packed * Hidden::SIZE * 2) as i32,
                    "chip {chip} slot {slot}"
                );
            }
        }
    }

    #[device(chip = 4)]
    fn place_bands(
        device: &mut Device,
        ids: &Slots,
        ranks: &HbmTensor<i32, Chips, m![E]>,
    ) -> (Slots, Slots, super::Pairs, super::balance::ByteTable) {
        let selected: super::IdBlocks<Long> = ids.to_dm(&mut device.tdma);
        let (mask, running) = super::long_counts(device, &selected, ranks);
        let (input, count, transfers) =
            super::dispatch_bands::<Long, Hidden>(device, mask, running, ranks);
        let output = super::compact_outputs(device, &input, &count);
        (input, output, count, transfers.factors)
    }

    /// Check every address and transfer, including a full table of
    /// 212 groups, no 96-row groups, and all possible tail widths.
    #[tokio::test(flavor = "current_thread")]
    async fn band_dispatch_matches_serial_prefix() {
        let mut device = crate::tests::open(place_bands.topology());
        let ranks = replicated(&mut device, &(0..128i32).rev().collect::<Vec<_>>()).await;
        for spread in [
            8, 9, 31, 32, 54, 63, 64, 72, 83, 84, 85, 86, 96, 113, 127, 128,
        ] {
            // Touch every expert once, then concentrate the remaining
            // assignments. With 84 active experts this gives 84*97+44.
            let ids = (0..8192)
                .map(|i| if i < 128 { i } else { (i - 128) % spread })
                .collect::<Vec<i32>>();
            let device_ids = replicated(&mut device, &ids).await;
            let (input, output, count, factors) =
                launch(place_bands, (&mut device, &device_ids, &ranks))
                    .await
                    .unwrap();
            let mut histogram = [0usize; 128];
            for &id in &ids {
                histogram[id as usize] += 1;
            }
            let mut full = [0; 128];
            let mut tail = [0; 128];
            let mut owners = Vec::new();
            let mut packed = 0;
            let mut ends = [0; 3];
            for (field, size) in [3, 2, 1].into_iter().enumerate() {
                let base = owners.len();
                for (i, &n) in histogram.iter().enumerate() {
                    let units = n.div_ceil(32);
                    if size == 3 {
                        full[i] = owners.len();
                        owners.extend(std::iter::repeat_n(i, units / 3));
                    } else if units % 3 == size {
                        tail[i] = owners.len();
                        owners.push(i);
                    }
                }
                packed += ((owners.len() - base) as i32) << (10 * field);
                ends[field] = owners.len().next_multiple_of(16);
            }
            assert!(ends.iter().sum::<usize>() <= 416);
            let count = count
                .to_host::<m![{ Chips }, 1]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_eq!(count, vec![packed; 4]);
            let factors = factors
                .to_host::<m![{ Chips }, { Symbol<super::balance::Capacity> }]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            owners.resize(256, 0);
            let expected = owners
                .into_iter()
                .map(|i| 32 * i as i32)
                .collect::<Vec<_>>();
            assert_eq!(factors, expected.repeat(4));
            let mut reads = Vec::new();
            let mut writes = Vec::new();
            let mut seen = [0; 128];
            for id in ids {
                let e = id as usize;
                let rank = seen[e];
                seen[e] += 1;
                let groups = histogram[e].div_ceil(32) / 3;
                let g = if rank / 96 < groups {
                    full[e] + rank / 96
                } else {
                    tail[e]
                };
                let start = 32 * (g.min(ends[0]) + g.min(ends[1]) + g);
                reads.push(((96 * g + rank % 96) * 12288) as i32);
                writes.push(((start + rank % 96) * 12288) as i32);
            }
            for (tensor, expected) in [(input, reads), (output, writes)] {
                let actual = tensor
                    .to_host::<m![{ Chips }, Long, Eight]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                assert_eq!(actual, expected.repeat(4), "spread {spread}");
            }
        }
    }

    #[device(chip = 4)]
    fn place_split<R: AxisName>(
        device: &mut Device,
        ids: &HbmTensor<i32, Chips, m![R,Eight,1#2]>,
        ranks: &HbmTensor<i32, Chips, m![E]>,
    ) -> (
        HbmTensor<i32, Chips, m![R, Eight]>,
        HbmTensor<i32, Chips, m![1]>,
        HbmTensor<i32, Chips, m![1]>,
        HbmTensor<i32, Chips, m![E, Eight % 2]>,
        HbmTensor<i32, Chips, m![E, Eight % 2]>,
    ) {
        super::check_split::<R, Hidden>(device, ids, ranks)
    }
    #[tokio::test(flavor = "current_thread")]
    async fn split_dispatch_matches_serial_prefix() {
        let mut device = crate::tests::open(place_split.topology());
        check_split::<TestRows>(&mut device).await;
        check_split::<Width<256>>(&mut device).await;
        check_split::<Width<512>>(&mut device).await;
        check_split::<Width<1024>>(&mut device).await;
    }

    async fn check_split<R: AxisName>(device: &mut Device) {
        let ranks = replicated(device, &(0..128).rev().collect::<Vec<i32>>()).await;
        // Exercise step and padding limits, including split pairs at 1,024 rows.
        let width = if R::SIZE >= 512 { 64 } else { 32 };
        // Large steps start at the end of the allocation. Only the
        // 512-row layout can use the entire allocation without lookahead.
        let (last_step, max_pairs) = match R::SIZE {
            512 => (7, 128),
            1024 => (12, 192),
            _ => (8, 128),
        };
        let half = width / 2;
        let blocks = |len: usize| (len + half - 1) / width;

        let cases = match R::SIZE {
            1024 => 18,
            512 => 14,
            _ => 10,
        };
        for seed in 0..cases {
            let mut seen = [0usize; 128];
            let mut input = Vec::new();
            let mut expected = Vec::new();
            for r in 0..R::SIZE {
                for k in 0..8 {
                    let slot = r * 8 + k;
                    let e = match seed {
                        // Eight choices per row, separated by 1,024 assignments.
                        16 | 17 => match k * 1024 + r {
                            x @ 0..3056 => x % 61,
                            x @ 3056..6932 => 61 + (x - 3056) % 51,
                            x @ 6932..7232 => 112 + (x - 6932) % 15,
                            _ => 127,
                        },
                        15 if slot < 88 * 84 => slot % 88,
                        15 => 88 + (slot - 88 * 84) % 40,
                        14 if slot < 128 => slot,
                        14 if slot < 128 + 102 * 32 => (slot - 128) % 102,
                        14 => (slot - 128 - 102 * 32) % 75,
                        12 if slot < 128 * 33 => slot % 128,
                        12 => (slot - 128 * 33) % 62,
                        13 if R::SIZE == 512 && slot < 128 => slot,
                        13 if R::SIZE == 512 => (slot - 128) % 124,
                        13 if slot < 128 * 16 => slot % 128,
                        13 => (slot - 128 * 16) % 96,
                        10 if slot < 128 * 17 => slot % 128,
                        10 => (slot - 128 * 17) % 60,
                        11 if slot < 128 => slot,
                        11 if slot < 128 + 106 * 16 => (slot - 128) % 106,
                        11 => (slot - 128 - 106 * 16) % 71,
                        9 if slot < 97 * 17 => slot % 97,
                        9 if slot < 97 * 17 + 18 * 16 => (slot - 97 * 17) % 18,
                        9 => 97 + (slot - 97 * 17 - 18 * 16) % 31,
                        8 if slot < 113 * 17 => slot % 113,
                        8 if k >= 4 => k - 4,
                        8 => 113 + (4 * r + k) % 15,
                        7 => slot % 127,
                        6 if slot < 119 * 17 => slot % 119,
                        6 => 119 + (slot - 119 * 17) % 9,
                        5 if r < 255 => slot % 120,
                        5 => 120 + k,
                        0 => k,
                        1 => (r * 37 + k * 3) % 128,
                        2 if r <= R::SIZE / 2 => (r * 17 + k * 29) % 128,
                        2 => k * 16,
                        3 => (r * 19 + k * 17) % 113,
                        _ if k == 0 => 127,
                        _ => (r * 17 + k * 29) % 127,
                    };
                    // Seed 17 retains one wide group and spills 28 halves for expert 111.
                    let e = match (seed, e) {
                        (17, 111) => 127,
                        (17, 127) => 111,
                        _ => e,
                    };
                    input.extend([e as i32, 0]);
                    expected.push((e, seen[e]));
                    seen[e] += 1;
                }
            }
            let ids: HbmTensor<i32, Chips, m![R,Eight,1#2]> = replicated(device, &input).await;
            let (a, n, m, f, h) = launch(place_split, (&mut *device, &ids, &ranks))
                .await
                .unwrap();
            let a = a
                .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let n = n
                .to_host::<m![{ Chips }, 1]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let m = m
                .to_host::<m![{ Chips }, 1]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let f = f
                .to_host::<m![{ Chips }, E, Eight % 2]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let h = h
                .to_host::<m![{ Chips }, E, Eight % 2]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let mut start = [0; 128];
            let mut tail = [0; 128];
            let mut large = Vec::new();
            let mut small = Vec::new();

            let total: usize = seen.iter().map(|&len| blocks(len)).sum();
            let tails = seen.iter().filter(|&&n| n > blocks(n) * width).count();
            let groups = total + tails;
            // Splitting the final partial packet of pairs saves one large
            // step when every extra group fits in a vacant slot.
            let capacity = if R::SIZE >= 512 && total % 16 <= groups.next_multiple_of(16) - groups {
                total / 16 * 16
            } else {
                total.next_multiple_of(16)
            };
            // At 512 inputs, even a uniform assignment uses a large first step.
            let capacity = if R::SIZE == 512 {
                capacity.max(16)
            } else {
                capacity
            };
            let mut spare = capacity.saturating_sub(total);
            let mut limits = [0; 128];
            for (e, len) in seen.iter().enumerate() {
                start[e] = large.len() * width;
                tail[e] = small.len() * half;
                let orphan = usize::from(*len > blocks(*len) * width);
                let extra = spare.min(orphan);
                spare -= extra;
                let wanted = blocks(*len) + extra;
                let paired = wanted.min(capacity - large.len());
                let split = wanted - paired;
                limits[e] = width * paired;
                large.extend(std::iter::repeat_n(e as i32 * 32, paired));
                small.extend(std::iter::repeat_n(
                    e as i32 * 32,
                    orphan - extra + 2 * split,
                ));
            }
            assert_eq!(large.len().div_ceil(16), capacity / 16);
            assert_eq!(
                large.len().div_ceil(16) + small.len().div_ceil(16),
                groups.div_ceil(16)
            );
            if R::SIZE >= 512 {
                let weights = groups.div_ceil(16);
                let units = (2 * total + tails).div_ceil(16);
                assert_eq!(
                    2 * large.len().div_ceil(16) + small.len().div_ceil(16),
                    units.max(weights + 1)
                );
            }
            assert!(large.len() <= max_pairs);
            let counts = (total, large.len(), small.len());
            match (R::SIZE, seed) {
                (1024, 12) => assert_eq!(counts, (190, 190, 0)),
                (1024, 13) => assert_eq!(counts, (96, 96, 128)),
                (1024, 14) => assert_eq!(counts, (177, 176, 28)),
                (1024, 15) => assert_eq!(counts, (88, 80, 144)),
                (1024, 16 | 17) => assert_eq!(counts, (127, 112, 96)),
                (512, 10) => assert_eq!(counts, (60, 64, 64)),
                (512, 11) => assert_eq!(counts, (71, 80, 48)),
                (512, 12) => assert_eq!(counts, (0, 16, 112)),
                (512, 13) => assert_eq!(counts, (124, 128, 0)),
                (256, 5) => assert_eq!((large.len(), small.len()), (128, 0)),
                (256, 9) => assert_eq!(counts, (97, 112, 34)),
                _ => {}
            }
            for chip in 0..4 {
                assert_eq!(n[chip], large.len().div_ceil(16) as i32);
                assert_eq!(m[chip], small.len().div_ceil(16) as i32);
                for (table, groups) in [(&f, &large), (&h, &small)] {
                    let entries = &table[chip * 256..(chip + 1) * 256];
                    assert_eq!(&entries[..groups.len()], groups);
                    assert!(entries[groups.len()..].iter().all(|&x| x == 0));
                }
                assert!(
                    (2 * n[chip] + m[chip]) * 16
                        <= match R::SIZE {
                            512 => 256,
                            1024 => 384,
                            _ => 288,
                        }
                );
                for (i, &(e, x)) in expected.iter().enumerate() {
                    let limit = limits[e];
                    let packed = if x < limit {
                        let r = start[e] + x;
                        let step = width * 16;
                        (last_step - r / step) * step + r % step
                    } else {
                        tail[e] + x - limit
                    };
                    assert_eq!(
                        a[chip * expected.len() + i],
                        (packed * 12288) as i32,
                        "seed {seed} index {i} chip {chip} e {e} rank {x}"
                    );
                }
            }
        }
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
    if const { matches!(R::SIZE, 4 | 8 | 16 | 32 | 64 | 128) } {
        // SAFETY: no row changes slice. Only the first R senders in
        // the first 128-slice ring are active.
        let local = unsafe { packed.reshape() };
        broadcast::<R, R>(device, &local)
    } else if const { R::SIZE == 256 } {
        let local = packed.to_dm(&mut device.tdma);
        broadcast::<R, E>(device, &local)
    } else {
        // Partial prefill widths use the HBM fallback.
        let table: Offsets<R> = packed.to_hbm(&mut device.tdma);
        let copies: DmTensor<i32, Chips, Cluster, m![1#2,128], m![R, Eight]> =
            table.to_dm(&mut device.tdma);
        // SAFETY: each of the first E slices holds a row-major table.
        unsafe { copies.reshape() }
    }
}

fn pack<R: AxisName, C: M, D: VeScalar>(
    device: &mut Device,
    slots: &super::Slots<D, R, C>,
) -> DmTensor<D, Chips, C, m![R #256], m![Eight]> {
    let packed: DmTensor<D, Chips, C, m![R #256], m![Eight]> = device
        .main
        .begin(slots.view())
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

fn compact_dispatch<R: AxisName, H: AxisName, Group: AxisName>(
    device: &mut Device,
    ids: &super::Slots<i32, R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Offsets<R>, Pairs, Transfers) {
    if const { R::SIZE == 4 } {
        return direct_dispatch::<R, H>(device, ids, ranks);
    }
    let (mask, running) = row_counts(device, ids, ranks);
    // A 64-row decode uses eight activations per expert group. Its
    // prefill counterpart uses sixteen and counts whole steps.
    let (count, transfer, start) = if const { Group::SIZE == 8 } {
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
    // Round to half-width units. Two units form a large group.
    // A final odd unit can fill a free slot or run at half width.
    let counts = if const { R::SIZE >= 512 } {
        groups::<R, 5>(device, &prefix)
    } else {
        groups::<R, 4>(device, &prefix)
    };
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
    let ((large_count, large_weights, first), (single_count, single_weights, starts), large) =
        if const { R::SIZE >= 512 } {
            balance::split::<64, 32>(device, &large, &singles, ranks)
        } else {
            balance::split::<32, 16>(device, &large, &singles, ranks)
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
            const { if R::SIZE >= 512 { 64 } else { 32 } },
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
                    -13313
                } else if R::SIZE == 512 {
                    -8193
                } else {
                    -4609
                }
            },
        )
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    let encoded = place_groups(device, &prefix, &span, &ends, &starts);
    // Single groups start at the front. Large groups grow from
    // the back, so they never need the single count. XOR with the negated step size
    // reverses the order of steps without changing rows inside.
    // At most (8*256 + 128*15)/16 = 248 units of 16 rows are live.
    // Padding the singles adds at most 15 units. Padding the
    // pairs adds at most 30. The two regions each occupy a
    // multiple of 16 units, so at most floor((248+15+30)/16)*16 = 288.
    // Filling vacant paired slots leaves the padded pair region unchanged
    // and can only reduce the size of the single region.
    // At 512 inputs there are at most (4096+128*31)/32 = 252 units.
    // Padding takes this to at most 256. Forcing a first large step
    // only happens with fewer than 16 pairs. In that case the at most
    // 2*15 + 128 live units round to 160, plus 16 for that first step.
    // At 1,024 inputs there are at most (8192+128*31)/32 = 380
    // live units. fit_long() rounds this to a multiple of 16, at most 384.
    // If some pairs split, the short groups of each expert remain
    // contiguous above its large-group span.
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
            Branched::imm(YES, const { if R::SIZE >= 512 { -1024 } else { -512 } }),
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
#[cfg(test)]
fn check_compact<R: AxisName, H: AxisName>(
    device: &mut Device,
    ids: &Indices<R, Eight, Chips>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Offsets<R>, Pairs, HbmTensor<i32, Chips, m![E, Eight % 2]>) {
    let ids: super::Slots<i32, R> = ids.to_dm(&mut device.tdma);
    let (offsets, n, transfers) = if const { R::SIZE <= 64 } {
        compact_dispatch::<R, H, Eight>(device, &ids, ranks)
    } else {
        compact_dispatch::<R, H, crate::tensor::axis::Sixteen>(device, &ids, ranks)
    };
    (offsets, n, factor_table(device, &transfers))
}

#[cfg(test)]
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

#[cfg(test)]
fn check_split<R: AxisName, H: AxisName>(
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
        let mut selected = IdBlocks::<R>::new();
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
    selected: &mut IdBlocks<R>,
    ids: &super::Slots<i32, Half, m![2]>,
    i: usize,
) {
    // SAFETY: name the cluster and slice bits of these 512 rows.
    // The eight IDs in each packet retain their routing order.
    let packed: DmTensor<i32, Chips, m![R % 512 / 256], m![R % 256], m![Eight]> =
        unsafe { pack(device, ids).reshape() };
    packed.view().to_dm_view(
        &mut device.tdma,
        selected
            .view_mut()
            .tile::<m![R / 512], 1, m![R/512=1#{!}2,R%512/E,Eight]>(i),
    );
}

fn long_counts<R: AxisName>(
    device: &mut Device,
    selected: &IdBlocks<R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Hits<R>, Running<R>) {
    let hits = broadcast::<R, E>(device, selected);
    scan(device, hits, ranks)
}

/// Invert the route assignment. Instead of copying each activation to eight
/// locations in sorted order, write its source address to those locations.
/// Offsets for the final output gather still use the original row stride.
fn source_offsets<R: AxisName, H: AxisName, A: AxisName, const EARLY: bool, const BANDS: usize>(
    device: &mut Device,
    ranks: &HbmTensor<i32, Chips, m![E]>,
    offsets: &Offsets<R>,
) -> (Option<SourceOffsets<A>>, Option<SourceOffsets<A>>) {
    const {
        assert!(H::SIZE == 6144 && E::SIZE == 128);
        assert!(matches!(R::SIZE, 512 | 1024) && A::SIZE * Unit::SIZE < 32768);
    }
    type Index = m![E #256];
    type Packet = m![Record % 8];
    type Tile = m![Eight, Record / 8];
    type Updates = DmTensor<i32, Chips, Cluster, Index, m![Eight, Record]>;
    // Rank i is 127-i. Use it to number each block of 128 inputs.
    let raw: Word = ranks.to_dm(&mut device.tdma);
    let row: Word = device
        .main
        .begin(raw.view())
        .fetch::<m![1], m![1#2]>()
        .collect::<m![1], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitXor, 127)
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    let ord = balance::lane(device, &row);
    axes![Pad = 128];
    // SAFETY: Pad names the same 128 contiguous words. These copies
    // supply aligned packets that the vector logic clears before use.
    let source: DmTensor<i32, Chips, Cluster, Index, m![Pad]> =
        unsafe { ranks.view().reshape::<Chips, m![Pad]>() }.to_dm(&mut device.tdma);
    let targets: DmTensor<i32, Chips, Cluster, m![R/8 #256], m![R % 8, Eight]> =
        offsets.to_dm(&mut device.tdma);
    // For sorted slot j, the input to this conversion is 12,288*j.
    // Shifting by 12 gives 3*j and multiplying by 10,923 gives
    // (32,768+1)*j. The next shift recovers j exactly for j < 32,768.
    // Eight consecutive packets per slice yield aligned HBM writes.
    let positions: DmTensor<i32, Chips, Cluster, m![R/8 #256], m![R % 8, Eight]> = device
        .main
        .begin(targets.view())
        .fetch::<m![R % 8], m![Eight]>()
        .collect::<m![R % 8], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::ArithRightShift, 12)
        .vector_fxp(FxpBinaryOp::MulInt, 10923)
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    let precise: DmTensor<i32, Chips, Cluster, m![R/8 #256], m![R % 8, Eight]> = device
        .main
        .begin(positions.view())
        .fetch::<m![R % 8], m![Eight]>()
        .collect::<m![R % 8], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::ArithRightShift, 15)
        .vector_fxp(FxpBinaryOp::MulInt, (Record::SIZE * 4) as i32)
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    // SAFETY: split the consecutive input rows into 128-row blocks.
    let positions: HbmTensor<i32, Chips, m![R / 128, E, Eight]> =
        unsafe { precise.to_hbm::<m![R, Eight]>(&mut device.tdma).reshape() };
    type SeedSlice<A, const BANDS: usize> = m![A/{BANDS} #256];
    // Initialize unused records to address zero for safe lookahead.
    // SAFETY: as above, keep all 128 words in each local copy.
    let data: DmTensor<i32, Chips, Cluster, SeedSlice<A, BANDS>, m![Pad]> =
        unsafe { ranks.view().reshape::<Chips, m![Pad]>() }.to_dm(&mut device.tdma);
    let part = data.view().tile::<m![Pad], 64, m![Pad=64#Pad]>(0);
    // SAFETY: the active 64 words retain the original 128-word stride.
    let zeros = unsafe { part.reshape::<Chips, Cluster, SeedSlice<A, BANDS>, m![Record #128]>() };
    let seed: DmTensor<i32, Chips, Cluster, SeedSlice<A, BANDS>, m![A % { BANDS }, Unit, Record]> =
        device
            .main
            .begin(zeros)
            .fetch::<m![A % { BANDS }, Unit, Record / 8], Packet>()
            .collect::<m![A % { BANDS }, Unit, Record / 8], Packet>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_final()
            .commit_trim::<Packet>()
            .commit();
    let mut index: HbmTensor<i32, Chips, m![A, Unit, Record]> = seed.to_hbm(&mut device.tdma);
    let mut scatter = |device: &mut Device, i: usize| {
        let small = source.view().tile::<m![Pad], 64, m![Pad=64#Pad]>(0);
        // SAFETY: preserve the same packet width and stride as above.
        let replicated = unsafe { small.reshape::<Chips, Cluster, Index, m![Record #128]>() };
        let src: Updates = device
            .main
            .begin(replicated)
            .fetch::<Tile, Packet>()
            .collect::<Tile, Packet>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, &ord)
            .vector_fxp(FxpBinaryOp::AddFxp, (i * 128) as i32)
            .vector_fxp(FxpBinaryOp::MulInt, (H::SIZE * 2) as i32)
            .vector_final()
            .commit_trim::<Packet>()
            .commit();
        let idx = positions
            .view()
            .tile::<m![R / 128], 1, m![R/128=1#(R/128),E,Eight]>(i);
        // SAFETY: this view covers a single block of 128 input rows.
        index
            .view_mut()
            .scatter::<m![A, Unit], m![Record]>()
            .by_byte_offsets::<m![E, Eight]>(unsafe { idx.reshape::<Chips, m![E, Eight]>() })
            .from_dm(&mut device.tdma, src);
    };
    // Each call supplies a compile-time immediate for its block base.
    scatter(device, 0);
    scatter(device, 1);
    scatter(device, 2);
    scatter(device, 3);
    if const { R::SIZE == 1024 } {
        scatter(device, 4);
        scatter(device, 5);
        scatter(device, 6);
        scatter(device, 7);
    }
    let all: DmTensor<i32, Chips, Cluster, m![A/{BANDS} #256], m![A % { BANDS }, Unit, Record]> =
        index.to_dm(&mut device.tdma);
    // Pack the first words in pairs to keep the final DMA contiguous.
    let ids: DmTensor<i32, Chips, Cluster, m![A/{BANDS} #256], m![A % { BANDS }, Unit]> = device
        .main
        .begin(
            all.view()
                .tile::<m![Record], 1, m![A%{BANDS},Unit,Record=1#Record]>(0),
        )
        .fetch::<m![A % { BANDS }, Unit], m![1#2]>()
        .collect::<m![A % { BANDS }, Unit], m![1#8]>()
        .transpose::<m![A % { BANDS }, Unit / 2], m![Unit%2#8]>()
        .commit_trim::<m![Unit % 2]>()
        .commit();
    let halves = if const { !EARLY } {
        // Each wide read consumes the same 32-row band across sixteen
        // groups. Place that band index ahead of the group index so the
        // entire offset list is contiguous. The separate 32-row tail
        // of the two-band schedule also needs the ordinary order.
        let paired = ids.to_hbm::<m![A / { BANDS } / 16, A % { BANDS }, A / { BANDS } % 16, Unit]>(
            &mut device.tdma,
        );
        // SAFETY: flatten the packet order for the shared table type.
        // The wide reader restores the packet axes before indexing.
        Some(unsafe { paired.reshape() })
    } else {
        None
    };
    let singles = if const { BANDS == 2 } {
        Some(ids.to_hbm(&mut device.tdma))
    } else {
        None
    };
    (singles, halves)
}

// Reserve 96 positions for every group in the input lookup. At most
// 212 groups round to 224 slots, or 672 bands. Only the compact subset
// is materialized as projected rows.
fn dispatch_bands<R: AxisName, H: AxisName>(
    device: &mut Device,
    mask: Hits<R>,
    prefix: Running<R>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Offsets<R>, Pairs, Transfers) {
    let units = groups::<R, 5>(device, &prefix);
    let (count, transfer, span, end, start) = balance::plan_bands(device, &units, ranks);
    let span = balance::lane(device, &span);
    let encoded = place_groups(device, &prefix, &span, &end, &start);
    let packed: Running<R> = device
        .main
        .begin(encoded.view())
        .fetch::<m![R], m![1#2]>()
        .collect::<m![R], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, 1)
        .vector_fxp(FxpBinaryOp::MulInt, (H::SIZE * 2) as i32)
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    (blend(device, &mask, &packed), count, transfer)
}

// The projection omits one band per group beyond the 96-row packets
// and one more beyond the 64-row packets. Correct each original byte
// offset after projection, preserving the original token and slot order.
fn compact_outputs<R: AxisName>(
    device: &mut Device,
    offsets: &Offsets<R>,
    count: &Pairs,
) -> Offsets<R> {
    const {
        assert!(R::SIZE == 1024);
    }
    type Routes<R> = DmTensor<i32, Chips, Cluster, m![R/8 #256], m![R % 8, Eight]>;
    let targets: Routes<R> = offsets.to_dm(&mut device.tdma);
    // A group occupies 96*12288 = 9*2^17 bytes in the input lookup.
    // After the first shift the quotient is below 9*224. Dividing it
    // by nine via (x*3641)>>15 is exact since 9*3641 = 32768+1.
    let group: Routes<R> = device
        .main
        .begin(targets.view())
        .fetch::<m![R % 8], m![Eight]>()
        .collect::<m![R % 8], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::ArithRightShift, 17)
        .vector_fxp(FxpBinaryOp::MulInt, 3641)
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    let (threes, twos) = balance::band_limits(device, count);
    let gap = |device: &mut Device, bound: &Word| -> Routes<R> {
        let lim = balance::lane(device, bound);
        // SAFETY: 1024/8 matches the 128 replicated expert slices.
        let limit: VrfTensor<i32, Chips, Cluster, m![R/8 #256], m![1#8]> = unsafe { lim.reshape() };
        device
            .main
            .begin(group.view())
            .fetch::<m![R % 8], m![Eight]>()
            .collect::<m![R % 8], m![Eight]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::ArithRightShift, 15)
            .vector_fxp(FxpBinaryOp::SubFxp, &limit)
            .vector_clip(ClipBinaryOpI32::Max, 0)
            .vector_final()
            .commit_trim::<m![Eight]>()
            .commit()
    };
    let g3 = gap(device, &threes);
    let g2 = gap(device, &twos);
    let g2 = device
        .sub
        .begin(g2.view())
        .fetch::<m![R % 8], m![Eight]>()
        .collect::<m![R % 8], m![Eight]>()
        .to_vrf::<m![R % 8, Eight]>();
    let bytes: Routes<R> = device
        .main
        .begin(g3.view())
        .fetch::<m![R % 8], m![Eight]>()
        .collect::<m![R % 8], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &g2)
        .vector_fxp(FxpBinaryOp::MulInt, 32 * 12288)
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    let bytes = device
        .sub
        .begin(bytes.view())
        .fetch::<m![R % 8], m![Eight]>()
        .collect::<m![R % 8], m![Eight]>()
        .to_vrf::<m![R % 8, Eight]>();
    let compact: Routes<R> = device
        .main
        .begin(targets.view())
        .fetch::<m![R % 8], m![Eight]>()
        .collect::<m![R % 8], m![Eight]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &bytes)
        .vector_final()
        .commit_trim::<m![Eight]>()
        .commit();
    compact.to_hbm(&mut device.tdma)
}

// Shift each one-based rank by the rows assigned to the full groups.
// Ranks through zero count back from their end. Positive ranks start
// at the short group assigned to this expert.
fn place_groups<R: AxisName>(
    device: &mut Device,
    prefix: &Running<R>,
    span: &VrfTensor<i32, Chips, Cluster, ByExpert, m![1#8]>,
    ends: &Word,
    starts: &Word,
) -> Running<R> {
    let boundary: Running<R> = device
        .main
        .begin(prefix.view())
        .fetch::<m![R], m![1#2]>()
        .collect::<m![R], m![1#8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, span)
        .vector_final()
        .commit_trim::<m![1#2]>()
        .commit();
    let end = balance::lane(device, ends);
    let start = balance::lane(device, starts);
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
    encoded
}
