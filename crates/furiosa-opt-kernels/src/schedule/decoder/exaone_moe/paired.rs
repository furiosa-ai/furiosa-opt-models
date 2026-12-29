//! Use the first half of the slices for queries and the second half for
//! keys. Both follow the usual per-head RMS and rotary arithmetic.
use super::*;
use crate::tensor::axis::{Lanes, Tile};
use crate::tensor::cache::Block;

axes![Dual = 2];
// At 256 rows, each cluster handles one consecutive 128-row band.
// Short decode keeps the single-cluster layout.
type Band<R> = Tile<R, 128>;
type Clusters<R> = m![R / ({Symbol<Band<R>>}) # 2];
type GroupRows<R> = m![R % ({Symbol<Band<R>>}) / ({Symbol<Lanes<R>>})];
type InSlice<R> = m![{GroupRows<R>}, Single];
type PairedHeads<R> = DmTensor<bf16, Chips, Clusters<R>, DualLanes<R>, m![{InSlice<R>}, Head]>;
type DualLanes<R> = m![Dual, {Layout<R>::Lanes}#8, LocalKvHeads, Groups];
type Pick<R> = m![Dual=1#2, {Layout<R>::Lanes}#8, LocalKvHeads, Groups];
type PickMut<R> = m![Dual=1#{!}2, {Layout<R>::Lanes}#8, LocalKvHeads, Groups];
impl Attention {
    pub(super) fn paired<R: AxisName, K: AxisName>(
        &self,
        device: &mut Device,
        input: &Input<R, K>,
        cache: &mut Pool,
        sliding: bool,
        (q, k, v): (
            impl Source<Chips = Chips>,
            impl Source<Chips = Chips>,
            impl Source<Chips = Chips>,
        ),
        active: Option<Live<(), R>>,
    ) -> Queries<R> {
        let mut heads: PairedHeads<R> = DmTensor::new();
        type Q<R> = m![Dual,{Layout<R>::Lanes}#8,LocalQuery/1024,LocalQuery%1024/128];
        type KSlice<R> = m![Dual,{Layout<R>::Lanes}#8,LocalKv/128,Groups];
        type QPart<R> = m![Dual=1#{!}2,{Layout<R>::Lanes}#8,LocalQuery/1024,LocalQuery%1024/128];
        type KPart<R> = m![Dual=1#{!}2,{Layout<R>::Lanes}#8,LocalKv/128,Groups];
        type HeadRows<R, H> = m![{InSlice<R>}, H%128];
        // SAFETY: each view names exactly the same two halves of 128
        // slices. The first holds one slice per query, the second broadcasts
        // each key to its eight queries. A head always has 128 features.
        unsafe {
            q.copy(
                device,
                heads
                    .view_mut()
                    .reshape::<Chips, Clusters<R>, Q<R>, HeadRows<R, LocalQuery>>()
                    .slice_tile::<m![Dual], 1, QPart<R>>(0),
            );
            k.copy(
                device,
                heads
                    .view_mut()
                    .reshape::<Chips, Clusters<R>, KSlice<R>, HeadRows<R, LocalKv>>()
                    .slice_tile::<m![Dual], 1, KPart<R>>(1),
            );
        }
        let mut pair: DmTensor<
            bf16,
            Chips,
            BroadcastClusters,
            m![LocalKv/128,1#128],
            m![R, KeyValue, LocalKv % 128],
        > = DmTensor::new();
        v.copy(
            device,
            pair.view_mut()
                .tile::<m![KeyValue], 1, m![R,KeyValue=1#{!}2,LocalKv%128]>(1),
        );
        // SAFETY: reinterpret each consecutive 128-feature block as one head.
        let mut pair: KvRows<R> = unsafe { pair.reshape() };
        let mut gain: DmTensor<bf16, Chips, Clusters<R>, DualLanes<R>, m![Head]> = DmTensor::new();
        self.q_norm.weight().tensor().view().to_dm_view(
            &mut device.tdma,
            gain.view_mut().slice_tile::<m![Dual], 1, PickMut<R>>(0),
        );
        self.k_norm.weight().tensor().view().to_dm_view(
            &mut device.tdma,
            gain.view_mut().slice_tile::<m![Dual], 1, PickMut<R>>(1),
        );
        let heads =
            Norm::<Head>::head_rows::<DualLanes<R>, InSlice<R>, _>(device, &heads, |_| gain);
        let heads = if sliding {
            crate::ops::rotary::rotate_heads::<
                DualLanes<R>,
                Band<R>,
                Head,
                Chips,
                Clusters<R>,
                R,
                GroupRows<R>,
            >(device, &heads, &input.rotation.low, &input.rotation.high)
        } else {
            // Both branches need their own output allocation. Retaining
            // the input in this branch creates a scratchpad dependency cycle.
            heads.to_dm(&mut device.tdma)
        };
        // SAFETY: in the key half all eight groups are replicas. Only
        // the selected copy of each key is read into the KV cache.
        let key = unsafe {
            heads.view().reshape::<Chips,Clusters<R>,m![Dual,{Layout<R>::Lanes}#8,LocalKvHeads,1#8],m![{InSlice<R>},Head]>()
        };
        key.slice_tile::<m![Dual], 1, m![Dual=1#2,{Layout<R>::Lanes}#8,LocalKvHeads,1#8]>(1)
            .to_dm_view(
                &mut device.tdma,
                pair.view_mut()
                    .tile::<m![KeyValue], 1, m![R,KeyValue=1#{!}2,Head]>(0),
            );
        let live = if let Some(live) = active {
            live
        } else {
            input.active()
        };
        scatter_rows(device, cache, &input.slots, &pair, live);
        let mut out = Queries::new();
        heads
            .view()
            .slice_tile::<m![Dual], 1, Pick<R>>(0)
            .to_hbm_view(&mut device.tdma, out.view_mut());
        out
    }
}

type KvRows<R> =
    DmTensor<bf16, Chips, BroadcastClusters, m![LocalKvHeads, 1 # 128], m![R, KeyValue, Head]>;

pub(super) fn scatter_rows<R: AxisName>(
    device: &mut Device,
    cache: &mut Pool,
    slots: &HbmTensor<i32, Chips, m![R]>,
    pair: &KvRows<R>,
    live: Live<(), R>,
) {
    if (const { R::SIZE < 4 || R::SIZE > 256 || !R::SIZE.is_power_of_two() }) || live.start() != 0 {
        return Scatter.forward(device, (cache, (slots, live), pair));
    }
    let count = live.rows();
    if count == R::SIZE {
        cache
            .tokens
            .scatter::<m![Block], m![LocalKvHeads, 1 # 128, KeyValue, Head]>()
            .by_byte_offsets(slots.view())
            .from_dm_view(&mut device.tdma, pair.view());
    } else {
        // Each set bit represents one aligned packet of live rows. For
        // example, a 13-row prefix uses [0,8), [8,12) and [12,13).
        packet::<R, 128>(device, cache, slots, pair, count);
        packet::<R, 64>(device, cache, slots, pair, count);
        packet::<R, 32>(device, cache, slots, pair, count);
        packet::<R, 16>(device, cache, slots, pair, count);
        packet::<R, 8>(device, cache, slots, pair, count);
        packet::<R, 4>(device, cache, slots, pair, count);
        packet::<R, 2>(device, cache, slots, pair, count);
        packet::<R, 1>(device, cache, slots, pair, count);
    }
}

fn packet<R: AxisName, const N: usize>(
    device: &mut Device,
    cache: &mut Pool,
    slots: &HbmTensor<i32, Chips, m![R]>,
    pair: &KvRows<R>,
    count: usize,
) {
    if (const { N < R::SIZE }) && count / N % 2 != 0 {
        let packet = count / N - 1;
        // SAFETY: the selected packet contains N consecutive slot offsets
        // on every chip. The scatter reads them without modifying them.
        let index: HbmTensor<i32, Chips, m![R % { N }]> = unsafe {
            slots
                .view()
                .tile::<m![R / { N }], 1, m![R/{N} = 1 # (R/{N}), R%{N}]>(packet)
                .reshape::<Chips, m![R % { N }]>()
                .alias()
        };
        cache
            .tokens
            .scatter::<m![Block], m![LocalKvHeads, 1 # 128, KeyValue, Head]>()
            .by_byte_offsets(index.view())
            .from_dm_view(
                &mut device.tdma,
                pair.view()
                    .tile::<m![R / { N }], 1, m![R/{N} = 1 # (R/{N}), R%{N}, KeyValue, Head]>(
                        packet,
                    ),
            );
    }
}
