//! Split sixteen decode rows between two sets of KV slices. Each slice
//! gets eight rows and eight columns, with the same eight 768-feature
//! contraction parts in the same order as the narrower decode path.

use super::*;
use crate::ops::linear::kernel::Rounded;

/// Narrower schedules have one group of four-column blocks. Sixteen
/// rows use two groups of eight-column blocks, each with a copy of K.
#[derive(Clone, Debug)]
pub(super) struct Columns<R>(PhantomData<R>);

impl<R: AxisName> AxisName for Columns<R> {
    const NAME: Ident = Ident::new("KvColumns");
    const SIZE: usize = if R::SIZE == 16 { 8 } else { 4 };
}

type Width<R> = Symbol<Columns<R>>;
type Cluster = m![LocalKv / 128];

pub(super) type KeyTile<R> = DmTensor<
    bf16,
    Chips,
    Cluster,
    m![{Width<R>}/4, LocalKv%128/({Width<R>}), Hidden/768],
    m![LocalKv%({Width<R>}),Hidden%768],
>;

type Slices<R> = m![R / 8, LocalKv % 128 / 8, Hidden / 768];
type Reduced<R> = m![R/8, LocalKv%128/8, 1#8];
type Weight<R> = DmTensor<bf16, Chips, Cluster, Slices<R>, m![LocalKv % 8, Hidden % 768]>;
type Lanes<R> = TrfTensor<bf16, Chips, Cluster, Slices<R>, m![R % 8], m![1, Hidden % 768]>;
type Projected<R> =
    DmTensor<bf16, Chips, Cluster, Reduced<R>, m![R % 8, LocalKv % 8 / 4, LocalKv % 4]>;

fn project<R: AxisName>(device: &mut Device, weight: &Weight<R>, lanes: &Lanes<R>) -> Projected<R> {
    let mut result = Projected::<R>::new();
    let sums = Contraction::<Hidden, LocalKv>::sums::<
        bf16,
        Cluster,
        Slices<R>,
        m![LocalKv % 8],
        m![Hidden % 768],
        m![1],
        m![R % 8],
        Chips,
    >(device, weight, lanes);
    Rounded::tail::<_, _, _, _, m![R % 8], m![LocalKv % 8 / 4, 1, R % 8], m![LocalKv % 4], _, _>(
        sums.vector_init()
            .vector_inter_slice_reduce::<Reduced<R>, m![LocalKv % 8, 1]>(InterSliceReduceOpF32::Add)
            .vector_final(),
        result.view_mut(),
    );
    result
}

fn write<R: AxisName>(device: &mut Device, values: &Projected<R>) -> Rows<R, LocalKv> {
    let contiguous: DmTensor<bf16, Chips, Cluster, m![1#256], m![R, LocalKv % 128]> =
        values.to_dm(&mut device.tdma);
    contiguous.to_hbm(&mut device.tdma)
}

impl Attention {
    pub(super) fn split_projections<R: AxisName>(
        &self,
        device: &mut Device,
        norm: &RmsNorm<Hidden, EPSILON, Chips, InDm<Hidden, Chips>>,
        spread: &Spread<Hidden, R, Chips>,
        query: &QueryTile,
        key: KeyTile<R>,
        output: &mut Resident<LocalQuery, Hidden, Chips>,
    ) -> (Rows<R, LocalQuery>, Rows<R, LocalKv>, Rows<R, LocalKv>) {
        const {
            assert!(R::SIZE == 16 && Hidden::SIZE == 6144 && LocalKv::SIZE == 256);
            assert!(Contraction::<Hidden, LocalKv>::SIZE == 768);
        }
        // SAFETY: the two identical copies of the key weights correspond to
        // the two consecutive groups of eight rows. No elements move.
        let key: Weight<R> = unsafe { key.reshape() };
        let value: Weight<R> = self.v_proj.weight.tensor().to_dm(&mut device.tdma);
        let normalized = norm.forward(device, spread);
        let input = InputBatch::<Hidden, LocalQuery, R, Chips>::normalized(device, &normalized);
        // Pack two adjacent RMSNorm slices together so each activation
        // broadcast stays inside its own 128-slice group.
        let grouped: DmTensor<bf16, Chips, Cluster, m![R/8,Hidden/64#128], m![R % 8, Hidden % 64]> =
            normalized.to_dm(&mut device.tdma);
        self.load_output::<3>(device, output, 0);
        let q = input.project_one(device, query);
        let lanes: Lanes<R> = device
            .sub
            .begin(grouped.view())
            .fetch::<m![R % 8], m![Hidden % 64]>()
            .switch::<Slices<R>, m![R % 8, 1, Hidden % 768 / 64]>(SwitchConfig::CustomBroadcast {
                ring_size: 128,
            })
            .collect::<m![R % 8, 1, Hidden % 768 / 16], m![Hidden % 16]>()
            .to_trf();
        let k = project::<R>(device, &key, &lanes);
        let v = project::<R>(device, &value, &lanes);
        (
            output::write::<Hidden, LocalQuery, R, Chips, 128>(device, &q),
            write::<R>(device, &k),
            write::<R>(device, &v),
        )
    }
}
