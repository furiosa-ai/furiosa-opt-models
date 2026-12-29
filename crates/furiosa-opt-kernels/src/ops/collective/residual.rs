//! Four-chip BF16 residual update. Each active slice owns a contiguous
//! region of each input and writes the corresponding output directly.

use super::{AllReduce, ChipMap, OutputScalar};
use crate::ops::pointwise::add::{Add, Term};
use crate::{Module, ops::collective, tensor::parallel::Parallel};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

type Chips = ChipMap<4>;
type OwnerRows = crate::tensor::axis::Rows<256>;
type Rows<R, W> = HbmTensor<bf16, Chips, m![R, W]>;

#[derive(Clone, Debug)]
struct Lanes<T, W>(PhantomData<(T, W)>);
impl<T: AxisName, W: AxisName> AxisName for Lanes<T, W> {
    const NAME: Ident = Ident::new("Lanes");
    const SIZE: usize = stripes(T::SIZE, W::SIZE);
}

// The two clusters handle disjoint halves of the rows, preserving each
// feature's chip reduction tree. Small decode steps use a single cluster.
#[derive(Clone, Debug)]
struct RowsPerCluster<T>(PhantomData<T>);
impl<T: AxisName> AxisName for RowsPerCluster<T> {
    const NAME: Ident = Ident::new("RowsPerCluster");
    const SIZE: usize = if T::SIZE == 8 || (T::SIZE >= 16 && T::SIZE.is_multiple_of(2)) {
        T::SIZE / 2
    } else {
        T::SIZE
    };
}
type Cluster<T> = m![T / ({Symbol<RowsPerCluster<T>>}) # 2];
axes![Packet = 16];
type Slices<S> = m![S # 256];
type Local<D, R, S, C> = DmTensor<D, Chips, C, Slices<S>, m![R, Packet]>;
type Stripe<T, W> = Local<bf16, Packets<T, W>, Lanes<T, W>, Cluster<T>>;
// Name every HBM dimension so the transfer preserves the physical order.
type Shape<T, W> =
    m![T / ({Symbol<RowsPerCluster<T>>}), {Symbol<Lanes<T,W>>}, {Symbol<Packets<T,W>>}, Packet];

#[derive(Clone, Debug)]
struct Packets<T, W>(PhantomData<(T, W)>);
impl<T: AxisName, W: AxisName> AxisName for Packets<T, W> {
    const NAME: Ident = Ident::new("Packets");
    const SIZE: usize = RowsPerCluster::<T>::SIZE * W::SIZE / Lanes::<T, W>::SIZE / Packet::SIZE;
}
type Pass<R, T> = m![R / ({Symbol<T>})];
type Stacked<R, T, W> = m![{Pass<R,T>},{Shape<T,W>}];

#[derive(Clone, Debug)]
struct Tile<R, W, const SPLIT: bool>(PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName, const SPLIT: bool> AxisName for Tile<R, W, SPLIT> {
    const NAME: Ident = Ident::new("ReduceRows");
    const SIZE: usize = collective::residual_rows(R::SIZE, SPLIT, W::SIZE / stripes(512, W::SIZE));
}

axes![Four = 4, ChipPair = 2];
// Each source's chip ID is two bits. The low bit selects a term,
// the high bit selects the FP32 pair (0,1) or (2,3).
type Sources = m![ChipPair, Term];
type Count<T, W> = Symbol<Quarter<Packets<T, W>>>;
type Divided<T, W> =
    m![T / ({Symbol<RowsPerCluster<T>>}), {Symbol<Lanes<T,W>>}, Four, {Count<T,W>}, Packet];
type DividedRows<R, T, W> = m![{Pass<R,T>}, {Divided<T,W>}];
type Received<T, W> = DmTensor<
    bf16,
    m![Four],
    Cluster<T>,
    Slices<Lanes<T, W>>,
    m![ChipPair,Term,{Count<T,W>},Packet],
>;
type Owned<T, W> =
    DmTensor<bf16, m![Four], Cluster<T>, Slices<Lanes<T, W>>, m![{Count<T,W>},Packet]>;

#[derive(Clone, Debug)]
struct Quarter<R>(PhantomData<R>);
impl<R: AxisName> AxisName for Quarter<R> {
    const NAME: Ident = Ident::new("QuarterBatch");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(4));
        R::SIZE / 4
    };
}

// With a sharded residual, each chip owns complete consecutive rows.
// Keeping Four outermost makes that partition visible to tensor DMA.
type Band<T, W> = m![T / ({Symbol<RowsPerCluster<T>>}), {Symbol<Lanes<T,W>>}, {Count<T,W>}, Packet];
type ByOwner<T, W> = m![Four,{Band<T,W>}];
// Gather into local HBM before filling the reduction stripes. The peer
// transfer into contiguous HBM plus a local read is faster than sending
// directly to the destination slices. Sources stay in chip order.
type Incoming<T, W> = HbmTensor<bf16, m![Four], m![{Sources},{Band<T,W>}]>;

/// A chip-local update already in HBM or the sum of two BF16 branches.
/// Combine branches in the tile used by the reduction to avoid a round trip.
trait Partial<R: AxisName, W: AxisName> {
    fn stripe<T: AxisName>(&self, device: &mut Device, pass: usize) -> Stripe<T, W>;

    fn scatter(&self, device: &mut Device) -> Received<R, W>;

    fn exchange<T: AxisName>(&self, device: &mut Device, pass: usize) -> Received<T, W> {
        let local = self.stripe::<T>(device, pass);
        // SAFETY: split each stripe into four consecutive quarters,
        // and relabel the source chips without changing their order.
        let parts = unsafe {
            local
                .reshape::<Sources, Cluster<T>, Slices<Lanes<T, W>>, m![Four,{Count<T,W>},Packet]>()
        };
        parts.to_dm(&mut device.tdma)
    }
}

impl<R: AxisName, W: AxisName> Partial<R, W> for Rows<R, W> {
    fn stripe<T: AxisName>(&self, device: &mut Device, pass: usize) -> Stripe<T, W> {
        // SAFETY: partition the contiguous rows into tiles, then flatten
        // each cluster's rows into adjacent stripes of complete packets.
        unsafe { self.view().reshape::<Chips, Stacked<R, T, W>>() }
            .tile::<Pass<R, T>, 1, m![{Pass<R,T>} = 1 # ({Pass<R,T>}), {Shape<T,W>}]>(pass)
            .to_dm(&mut device.tdma)
    }

    fn exchange<T: AxisName>(&self, device: &mut Device, pass: usize) -> Received<T, W> {
        let mut received = Received::<T, W>::new();
        // SAFETY: same partition as stripe(), with the four quarters
        // named so DMA can deliver each directly to its owner from HBM.
        unsafe { self.view().reshape::<Sources, DividedRows<R, T, W>>() }
            .tile::<Pass<R, T>, 1, m![{Pass<R,T>}=1 # ({Pass<R,T>}), {Divided<T,W>}]>(pass)
            .to_dm_view(&mut device.tdma, received.view_mut());
        received
    }

    fn scatter(&self, device: &mut Device) -> Received<R, W> {
        let mut received = Incoming::<R, W>::new();
        // SAFETY: four consecutive quarters, each split between clusters
        // and then into the same number of stripes per cluster.
        unsafe { self.view().reshape::<Sources, ByOwner<R, W>>() }
            .to_hbm_view(&mut device.tdma, received.view_mut());
        received.to_dm(&mut device.tdma)
    }
}

impl<R: AxisName, W: AxisName> Partial<R, W> for (&Rows<R, W>, &Rows<R, W>) {
    fn stripe<T: AxisName>(&self, device: &mut Device, pass: usize) -> Stripe<T, W> {
        let routed = self.0.stripe::<T>(device, pass);
        let shared = self.1.stripe::<T>(device, pass);
        // Add in FP32 and round the local shard before exchanging it.
        Add::of::<m![{Symbol<Packets<T,W>>}], m![Packet / 8], m![Packet % 8], Term, _, _, _, _>(
            device,
            (&routed, &shared),
        )
        .commit()
    }

    fn scatter(&self, device: &mut Device) -> Received<R, W> {
        type Input<R, W> =
            DmTensor<bf16, Sources, Cluster<R>, Slices<Lanes<R, W>>, m![Four,{Count<R,W>},Packet]>;
        let read = |device: &mut Device, tile: &Rows<R, W>| -> Input<R, W> {
            // SAFETY: same per-owner row layout as the direct scatter.
            unsafe { tile.view().reshape::<Sources, ByOwner<R, W>>() }.to_dm(&mut device.tdma)
        };
        let routed = read(device, self.0);
        let shared = read(device, self.1);
        let both: Input<R, W> =
            Add::of::<m![Four,{Count<R,W>}], m![Packet / 8], m![Packet % 8], Term, _, _, _, _>(
                device,
                (&routed, &shared),
            )
            .commit();
        let mut received = Incoming::<R, W>::new();
        both.view()
            .to_hbm_view(&mut device.tdma, received.view_mut());
        received.to_dm(&mut device.tdma)
    }
}

/// Add the BF16-rounded chip sum to a replicated BF16 residual.
/// All transfers preserve BF16 bits. Every addition uses FP32.
impl<R: AxisName, W: AxisName, P: Partial<R, W>> Module<(&Rows<R, W>, P)>
    for AllReduce<Parallel<4>>
{
    type Output = Rows<R, W>;

    fn forward(&self, device: &mut Device, (residual, input): (&Rows<R, W>, P)) -> Self::Output {
        const {
            assert!(W::SIZE.is_multiple_of(64) && W::SIZE <= 64 * 256);
        }
        if const { R::SIZE >= 16 || (R::SIZE == 8 && W::SIZE.is_multiple_of(128)) } {
            quarters::<R, Tile<R, W, true>, W>(device, input, residual)
        } else {
            tiled::<R, Tile<R, W, false>, W>(device, input, residual, |device, tile, prior| {
                self.whole::<Packets<Tile<R, W, false>, W>, Lanes<Tile<R, W, false>, W>, _>(
                    device, tile, prior,
                )
            })
        }
    }
}

impl AllReduce<Parallel<4>> {
    fn whole<R: AxisName, S: AxisName, C: M>(
        &self,
        device: &mut Device,
        tile: Local<bf16, R, S, C>,
        prior: Local<bf16, R, S, C>,
    ) -> Local<bf16, R, S, C> {
        // XOR 1 exchanges (0,1) and (2,3) in BF16. XOR 2 exchanges
        // their FP32 sums. All replicas keep the same pairwise tree
        // and round only after combining the two pairs.
        let other = tile
            .chip_shuffle([1, 0, 3, 2])
            .to_dm::<m![R, Packet]>(&mut device.tdma);
        let pair = add::<R, S, bf16, _>(device, tile, other);
        let peer = pair
            .chip_shuffle([2, 3, 0, 1])
            .to_dm::<m![R, Packet]>(&mut device.tdma);
        let update = rounded::<R, S, f32, _>(device, pair, peer);
        rounded::<R, S, bf16, _>(device, prior, update)
    }
}

/// Retain one contiguous quarter of the residual on each chip.
/// The following normalization then sees complete rows.
pub(crate) struct ReduceScatter<R>(pub PhantomData<R>);

impl<R: AxisName, Q: AxisName, W: AxisName, P: Partial<R, W>> Module<(&Rows<Q, W>, P)>
    for ReduceScatter<R>
{
    type Output = Rows<Q, W>;
    fn forward(&self, device: &mut Device, (residual, input): (&Rows<Q, W>, P)) -> Self::Output {
        const { assert!(R::SIZE == 4 * Q::SIZE && matches!(R::SIZE, 512 | 1024) && W::SIZE == 6144) }
        let received = input.scatter(device);
        let part = reduce::<R, W>(device, received, |device| {
            // SAFETY: each local band contains exactly Q complete rows.
            unsafe { residual.view().reshape::<m![Four], Band<R, W>>() }.to_dm(&mut device.tdma)
        });
        let out = part.to_hbm::<Band<R, W>>(&mut device.tdma);
        // SAFETY: restore this chip's contiguous Q rows.
        unsafe { out.reshape() }
    }
}

/// Half of each chip's residual band, in source chip order.
/// Keep this in HBM until the remaining projection tiles have finished.
pub(crate) struct HalfBand<R: AxisName, W: AxisName>(Incoming<R, W>);
impl<R: AxisName> ReduceScatter<R> {
    pub(crate) fn gathered<W: AxisName, Q: AxisName>(
        device: &mut Device,
        prior: &Rows<Q, W>,
        incoming: Rows<R, W>,
    ) -> Rows<Q, W> {
        const {
            assert!(R::SIZE == 4 * Q::SIZE);
        }
        // SAFETY: the original ranks' partial outputs are already contiguous
        // on the owner in the same order as after the four-way exchange.
        let received = unsafe {
            incoming
                .view()
                .reshape::<m![Four], m![{Sources},{Band<R,W>}]>()
        }
        .to_dm(&mut device.tdma);
        let part = reduce::<R, W>(device, received, |device| {
            unsafe { prior.view().reshape::<m![Four], Band<R, W>>() }.to_dm(&mut device.tdma)
        });
        // SAFETY: the local result has one quarter of the incoming rows.
        unsafe { part.to_hbm::<Band<R, W>>(&mut device.tdma).reshape() }
    }

    /// Each active slice holds one 3072-wide feature half for each
    /// destination rank. Write directly to the owner's contiguous band.
    pub(crate) fn expert_bands<W: AxisName, Q: AxisName>(
        device: &mut Device,
        prior: &Rows<Q, W>,
        input: DmTensor<bf16, Chips, m![W / 3072], m![OwnerRows #256], m![R / 256, W % 3072]>,
    ) -> Rows<Q, W> {
        const {
            assert!(R::SIZE == 1024 && Q::SIZE == 256 && W::SIZE == 6144);
        }
        let mut incoming = HbmTensor::<bf16, m![Four], m![{ Sources }, Q, W]>::new();
        // SAFETY: name the four source and destination ranks separately.
        // The slice number equals the row within each destination band.
        unsafe {
            input
                .view()
                .reshape::<Sources, m![W / 3072], m![Q #256], m![Four, W % 3072]>()
        }
        .to_hbm_view(&mut device.tdma, incoming.view_mut());
        // SAFETY: the four contributions for these rows are in source
        // order. Both operands use the normal residual reduction stripes.
        let received = unsafe {
            incoming
                .view()
                .reshape::<m![Four], m![{Sources},{Band<R,W>}]>()
        }
        .to_dm(&mut device.tdma);
        let part = reduce::<R, W>(device, received, |device| {
            unsafe { prior.view().reshape::<m![Four], Band<R, W>>() }.to_dm(&mut device.tdma)
        });
        // SAFETY: return the Q complete rows in original order.
        unsafe { part.to_hbm::<Band<R, W>>(&mut device.tdma).reshape() }
    }

    pub(crate) fn send<W: AxisName>(device: &mut Device, x: Rows<R, W>) -> HalfBand<R, W> {
        let mut target = Incoming::<R, W>::new();
        // SAFETY: split the four owner tiles without changing their order.
        unsafe { x.view().reshape::<Sources, ByOwner<R, W>>() }
            .to_hbm_view(&mut device.tdma, target.view_mut());
        HalfBand(target)
    }

    pub(crate) fn complete<W: AxisName, Q: AxisName>(
        device: &mut Device,
        residual: &Rows<Q, W>,
        first: HalfBand<R, W>,
        second: Rows<R, W>,
    ) -> Rows<Q, W> {
        const {
            assert!(R::SIZE == 512 && Q::SIZE == 256 && W::SIZE == 6144);
        }
        let second = Self::send(device, second);
        let mut out = Rows::<Q, W>::new();
        let mut store = |device: &mut Device, i: usize, x: HalfBand<R, W>| {
            // SAFETY: two contiguous 128-row halves partition the local residual.
            let local: Owned<R, W> =
                unsafe { residual.view().reshape::<m![Four], m![2,{Band<R,W>}]>() }
                    .tile::<m![2], 1, m![1 #2,{Band<R,W>}]>(i)
                    .to_dm(&mut device.tdma);
            let received = x.0.to_dm(&mut device.tdma);
            let part = reduce::<R, W>(device, received, |_| local);
            // SAFETY: each invocation replaces one different half.
            part.view().to_hbm_view(
                &mut device.tdma,
                unsafe { out.view_mut().reshape::<m![Four], m![2,{Band<R,W>}]>() }
                    .tile::<m![2], 1, m![1 #{!}2,{Band<R,W>}]>(i),
            );
        };
        store(device, 0, first);
        store(device, 1, second);
        out
    }
}

type Sum<'a, R, S, C> = VectorFinalTensor<
    'a,
    { Tu::Main },
    f32,
    Chips,
    C,
    Slices<S>,
    m![R, Packet / 8],
    m![Packet % 8],
>;

// Direct K-EXAONE dispatch places 32 stripes of 96 features on each
// cluster for each row. The weighted sum is already in this layout.
axes![ExpertPackets = 6];
type ExpertRows<R, H> = DmTensor<bf16, Chips, m![H / 3072], m![R #8,H%3072/96], m![H % 96]>;

#[derive(Clone, Debug)]
struct ExpertSlices<R>(PhantomData<R>);
impl<R: AxisName> AxisName for ExpertSlices<R> {
    const NAME: Ident = Ident::new("ExpertSlices");
    const SIZE: usize = 32 * R::SIZE;
}
impl AllReduce<Parallel<4>> {
    /// Add the two rounded expert outputs and run the usual TP4
    /// pairwise exchange, keeping both branches in DM throughout.
    pub(crate) fn add_expert_shards<R: AxisName, H: AxisName, C: M, S: M, W: M>(
        &self,
        device: &mut Device,
        residual: &Rows<R, H>,
        routed: ExpertRows<R, H>,
        shared: DmTensor<bf16, Chips, C, S, W>,
    ) -> Rows<R, H> {
        const {
            assert!(matches!(R::SIZE, 1 | 2 | 4) && H::SIZE == 6144);
        }
        type Slice<R, H> = Local<bf16, ExpertPackets, ExpertSlices<R>, m![H / 3072]>;
        let prior: ExpertRows<R, H> = residual.to_dm(&mut device.tdma);
        let shared: ExpertRows<R, H> = shared.to_dm(&mut device.tdma);
        // SAFETY: the first 32 * R slices are active in each cluster.
        // Each holds one stripe of six consecutive 16-element packets.
        let prior: Slice<R, H> = unsafe { prior.reshape() };
        let routed: Slice<R, H> = unsafe { routed.reshape() };
        let shared: Slice<R, H> = unsafe { shared.reshape() };
        let tile: Slice<R, H> =
            Add::of::<m![ExpertPackets], m![Packet / 8], m![Packet % 8], Term, _, _, _, _>(
                device,
                (&routed, &shared),
            )
            .commit();
        let output = self.whole::<ExpertPackets, ExpertSlices<R>, _>(device, tile, prior);
        // SAFETY: restore the same row and feature labels for writeback.
        let out: ExpertRows<R, H> = unsafe { output.reshape() };
        out.to_hbm(&mut device.tdma)
    }
}

#[cfg(test)]
mod tests {
    use super::{AllReduce, Chips, Parallel};
    use crate::Module;
    use crate::tensor::axis::Rows;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![Hidden = 6144];
    type Partial<R> = HbmTensor<bf16, Chips, m![R, Hidden]>;

    #[device(chip = 4)]
    fn sum<R: AxisName>(
        device: &mut Device,
        residual: &Partial<R>,
        input: Partial<R>,
    ) -> Partial<R> {
        AllReduce::<Parallel<4>>::default().forward(device, (residual, input))
    }

    #[device(chip = 4)]
    fn combined<R: AxisName>(
        device: &mut Device,
        residual: &Partial<R>,
        routed: &Partial<R>,
        shared: &Partial<R>,
    ) -> Partial<R> {
        AllReduce::<Parallel<4>>::default().forward(device, (residual, (routed, shared)))
    }

    async fn check<R: AxisName>(device: &mut Device, paired: bool) {
        let cells = R::SIZE * Hidden::SIZE;
        let input: Vec<_> = (0..4 * cells)
            .map(|i| {
                let chip = i / cells;
                let cell = i % cells;
                // The small terms disappear if the two large terms are not summed first.
                if cell % 13 == 0 {
                    return bf16::from_f32([67108864., -67108864., 1., 0.125][chip]);
                }
                // After the opposite signs cancel exactly, the update is halfway
                // between adjacent BF16 values. Exercise both directions of ties-to-even.
                if cell % 17 == 0 {
                    let base = if cell % 2 == 0 { 1. } else { 1.0078125 };
                    return bf16::from_f32([67108864., -67108864., base, 1. / 256.][chip]);
                }
                let word = (cell as u32 ^ ((chip as u32 + 1) << 26)).wrapping_mul(0x9e3779b9);
                let sign = (word >> 16) as u16 & 0x8000;
                let exponent = 102 + ((word >> 7) % 51) as u16;
                bf16::from_bits(sign | (exponent << 7) | (word as u16 & 127))
            })
            .collect();
        let prior: Vec<_> = (0..cells)
            .map(|i| {
                if i % 17 == 0 {
                    bf16::from_f32(0.)
                } else {
                    bf16::from_f32((i % 137) as f32 / 8. - 8.)
                }
            })
            .collect();
        let shared = |i: usize| bf16::from_f32((i % 1539) as f32 / 256. - 3.);
        let expected: Vec<_> = (0..cells)
            .map(|cell| {
                let val = |k: usize| {
                    let i = k * cells + cell;
                    let routed = input[i].to_f32();
                    if paired {
                        // The shared and routed parts round together on each
                        // chip before entering the cross-chip FP32 reduction.
                        bf16::from_f32(routed + shared(i).to_f32()).to_f32()
                    } else {
                        routed
                    }
                };
                let update = bf16::from_f32((val(0) + val(1)) + (val(2) + val(3)));
                bf16::from_f32(prior[cell].to_f32() + update.to_f32())
            })
            .collect();
        let partial: Partial<R> = HostTensor::<bf16, m![{ Chips }, R, Hidden]>::from_vec(input)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let residual: Partial<R> =
            HostTensor::<bf16, m![{ Chips }, R, Hidden]>::from_vec(prior.repeat(4))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let output = if paired {
            let other = HostTensor::<bf16, m![{ Chips }, R, Hidden]>::from_vec(
                (0..4 * cells).map(shared).collect::<Vec<_>>(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            launch(combined, (&mut *device, &residual, &partial, &other))
                .await
                .unwrap()
        } else {
            launch(sum, (&mut *device, &residual, partial))
                .await
                .unwrap()
        };
        let total = output
            .to_host::<m![{ Chips }, R, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert_eq!(total.len(), 4 * cells);
        for (i, got) in total.into_iter().enumerate() {
            assert_eq!(
                got.to_bits(),
                expected[i % cells].to_bits(),
                "paired {paired} rows {} chip {} cell {}, expected {} got {}",
                R::SIZE,
                i / cells,
                i % cells,
                expected[i % cells].to_f32(),
                got.to_f32()
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn reduction_matches_pairwise_f32() {
        let mut device = crate::tests::open(sum.topology());
        for paired in [false, true] {
            check::<Rows<1>>(&mut device, paired).await;
            check::<Rows<4>>(&mut device, paired).await;
            check::<Rows<8>>(&mut device, paired).await;
            check::<Rows<16>>(&mut device, paired).await;
            check::<Rows<32>>(&mut device, paired).await;
            check::<Rows<64>>(&mut device, paired).await;
            check::<Rows<128>>(&mut device, paired).await;
            check::<Rows<256>>(&mut device, paired).await;
            check::<Rows<512>>(&mut device, paired).await;
            check::<Rows<1024>>(&mut device, paired).await;
        }
    }
}

/// Each chip reduces a quarter of every stripe. Stream the two FP32
/// pair additions, so the quarter need not fit in a vector register.
fn quarters<R: AxisName, T: AxisName, W: AxisName>(
    device: &mut Device,
    input: impl Partial<R, W>,
    residual: &Rows<R, W>,
) -> Rows<R, W> {
    let mut output = HbmTensor::<bf16, m![4], DividedRows<R, T, W>>::new();
    // SAFETY: the residual is replicated. Match the same quarter on
    // every chip as the exchange uses for its local part.
    let prior = unsafe { residual.view().reshape::<m![4], DividedRows<R, T, W>>() };
    let mut update = |device: &mut Device, pass: usize| {
        let received = input.exchange::<T>(device, pass);
        let part = reduce(device, received, |device| {
            let mut owned = Owned::<T, W>::new();
            prior
                .tile::<Pass<R, T>, 1, m![{Pass<R,T>}=1 # ({Pass<R,T>}), {Divided<T,W>}]>(pass)
                .to_dm_view(&mut device.tdma, owned.view_mut());
            owned
        });
        // Gather the four quarters straight into replicated HBM.
        part.view().to_hbm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<Pass<R, T>, 1, m![{Pass<R,T>}=1 #{!} ({Pass<R,T>}), {Divided<T,W>}]>(pass),
        );
    };
    // A static single pass avoids carrying the HBM destination through
    // a nested device loop inside the sparse-layer loop.
    if const { <Pass<R, T> as M>::SIZE == 1 } {
        update(device, 0);
    } else {
        for pass in 0..<Pass<R, T> as M>::SIZE {
            update(device, pass);
        }
    }
    // SAFETY: the four adjacent quarters make up the original stripe
    // and each output chip holds the same complete row-major buffer.
    unsafe { output.reshape() }
}

// Issue the residual read while the first two pair sums are in flight.
fn reduce<T: AxisName, W: AxisName>(
    device: &mut Device,
    received: Received<T, W>,
    prior: impl FnOnce(&mut Device) -> Owned<T, W>,
) -> Owned<T, W> {
    let pairs: DmTensor<
        f32,
        m![Four],
        Cluster<T>,
        Slices<Lanes<T, W>>,
        m![ChipPair,{Count<T,W>},Packet],
    > = device
        .main
        .begin(received.view())
        .fetch::<m![ChipPair,{Count<T,W>},Term,Packet/8], m![Packet % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![ChipPair,{Count<T,W>},Term,Packet/8], m![Packet % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![ChipPair,{Count<T,W>},Packet/8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![Packet % 8]>()
        .commit();
    let owned = prior(device);
    let update: Owned<T, W> = device
        .main
        .begin(pairs.view())
        .fetch::<m![{Count<T,W>},ChipPair,Packet/8], m![Packet % 8]>()
        .collect::<m![{Count<T,W>},ChipPair,Packet/8], m![Packet % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<ChipPair, m![{Count<T,W>},Packet/8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .cast::<bf16, m![Packet%8 # 16]>()
        .commit_trim::<m![Packet % 8]>()
        .commit();

    Add::of::<Count<T, W>, m![Packet / 8], m![Packet % 8], Term, _, _, _, _>(
        device,
        (&owned, &update),
    )
    .commit()
}

// Divide each cluster's flat buffer into contiguous stripes. Using twice
// as many slices on long inputs shortens local transfers. Keep a multiple
// of four 16-element packets per stripe for the four-way exchange.
const fn stripes(rows: usize, width: usize) -> usize {
    // Four rows per cluster need 128 features to keep each quarter
    // contiguous for at least one 256-byte DMA transfer.
    if rows == 8 && width.is_multiple_of(128) {
        width / 128
    } else if rows >= 128 && rows.is_multiple_of(4) && width <= 32 * crate::ops::SLICES {
        width / 32
    } else {
        width / 64
    }
}

fn tiled<R: AxisName, T: AxisName, W: AxisName>(
    device: &mut Device,
    input: impl Partial<R, W>,
    residual: &Rows<R, W>,
    compute: impl Fn(&mut Device, Stripe<T, W>, Stripe<T, W>) -> Stripe<T, W>,
) -> Rows<R, W> {
    // Short decode uses a single whole-stripe exchange. Queue the
    // local update first, without a pass loop or tiled writeback.
    if const { R::SIZE <= 4 && R::SIZE == T::SIZE } {
        let tile = input.stripe::<T>(device, 0);
        let prior = residual.stripe::<T>(device, 0);
        let full = compute(device, tile, prior);
        let mut output = Rows::<R, W>::new();
        // SAFETY: there is exactly one tile in the flat row buffer.
        let target = unsafe { output.view_mut().reshape::<Chips, Shape<T, W>>() };
        full.view().to_hbm_view(&mut device.tdma, target);
        return output;
    }
    let mut output = Rows::<R, W>::new();
    for pass in 0..<Pass<R, T> as M>::SIZE {
        let tile = input.stripe::<T>(device, pass);
        let prior = residual.stripe::<T>(device, pass);
        let full = compute(device, tile, prior);
        // SAFETY: each pass writes the same contiguous partition it read.
        let target = unsafe { output.view_mut().reshape::<Chips, Stacked<R, T, W>>() };
        let target =
            target.tile::<Pass<R, T>, 1, m![{Pass<R,T>} = 1 #{!} ({Pass<R,T>}),{Shape<T,W>}]>(pass);
        full.view().to_hbm_view(&mut device.tdma, target);
    }
    output
}

fn add<R: AxisName, S: AxisName, D: OutputScalar, C: M>(
    device: &mut Device,
    low: Local<D, R, S, C>,
    high: Local<D, R, S, C>,
) -> Local<f32, R, S, C> {
    combine::<R, S, D, _, _>(device, low, high, |sum| {
        sum.commit_trim::<m![Packet % 8]>().commit()
    })
}

fn rounded<R: AxisName, S: AxisName, D: OutputScalar, C: M>(
    device: &mut Device,
    low: Local<D, R, S, C>,
    high: Local<D, R, S, C>,
) -> Local<bf16, R, S, C> {
    combine::<R, S, D, _, _>(device, low, high, |sum| {
        sum.cast::<bf16, m![Packet%8 # 16]>()
            .commit_trim::<m![Packet % 8]>()
            .commit()
    })
}

fn combine<R: AxisName, S: AxisName, D: OutputScalar, O: MaterializableScalar, C: M>(
    device: &mut Device,
    low: Local<D, R, S, C>,
    high: Local<D, R, S, C>,
    write: impl FnOnce(Sum<'_, R, S, C>) -> Local<O, R, S, C>,
) -> Local<O, R, S, C> {
    write(Add::stream::<
        D,
        m![R, Term, Packet / 8],
        m![R, Packet / 8],
        m![Packet % 8],
        Term,
        _,
        _,
        _,
        _,
    >(device, (low.view(), high.view())))
}
