use super::*;
use crate::Module;
use crate::ops::functional::linear::Groups;
use crate::ops::primitives::Fold;
use crate::ops::primitives::Monoid;
use crate::ops::primitives::Packets;
use crate::ops::primitives::fold::dot::products::{Between, Products, Stay, Through};
use crate::ops::primitives::method::{Direct, Sub};
use crate::ops::primitives::{Contramap, Routed};
use crate::tensor::mapping::RowGroups as Layout;
use std::marker::PhantomData;

type ProjectionSlices<KvHeads> = m![KvHeads % 4 / 2, Hidden / 32];
type Reduced<KvHeads, Head> = m![KvHeads % 4, Head / 2];
pub(super) type Weight<KvHeads, Head> = DmTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    ProjectionSlices<KvHeads>,
    m![KvHeads % 2, Head, Hidden % 32],
>;
type Input<KvHeads, Rows> =
    DmTensor<bf16, Chip, Cluster<KvHeads>, ProjectionSlices<KvHeads>, m![Rows, Hidden % 32]>;

#[derive(Debug, Clone)]
struct Aligned<T, const N: usize>(PhantomData<T>);

impl<T: M + 'static, const N: usize> AxisName for Aligned<T, N> {
    const NAME: Ident = Ident::new("Aligned");
    const SIZE: usize = T::SIZE.div_ceil(N) * N;
}

type RowFrame<Rows> = m![Rows # ({ Symbol<Aligned<Symbol<Rows>, 16>> })];

type Lanes<KvHeads, Rows> = TrfTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    ProjectionSlices<KvHeads>,
    Layout<Rows>::Lanes,
    m![{ Groups<Rows> }, Hidden % 32],
>;

type Projected<KvHeads, Head, Rows> = DmTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    Reduced<KvHeads, Head>,
    m![Head % 2, { Groups<Rows> }, { Layout<Rows>::Lanes } # 8],
>;

pub(super) fn order<KvHeads: AxisName, Head: AxisName, Rows: AxisName>(
    device: &mut Device,
    input: &Projected<KvHeads, Head, Rows>,
) -> DmTensor<bf16, Chip, m![2], KeySlice<KvHeads, Head>, m![Rows, Head % 4]> {
    let mut remapped: DmTensor<
        bf16,
        Chip,
        m![2],
        KeySlice<KvHeads, Head>,
        m![Head % 4, { RowFrame<Rows> }],
    > = DmTensor::new();
    input
        .view()
        .to_dm_view(&mut device.tdma, remapped.view_mut());
    let mut ordered: DmTensor<bf16, Chip, m![2], KeySlice<KvHeads, Head>, m![Rows, Head % 4]> =
        DmTensor::new();
    device
        .main
        .begin(remapped.view())
        .fetch::<m![{ RowFrame<Rows> } / 16, Head % 4], m![{ RowFrame<Rows> } % 16]>()
        .collect::<m![{ RowFrame<Rows> } / 16, Head % 4], m![{ RowFrame<Rows> } % 16]>()
        .transpose::<m![Rows], m![Head % 4 # 16]>()
        .commit_trim::<m![Head % 4]>()
        .commit_view(ordered.view_mut());
    ordered
}

pub(super) fn project<KvHeads: AxisName, Head: AxisName, Rows: AxisName>(
    device: &mut Device,
    key: &Weight<KvHeads, Head>,
    value: &Weight<KvHeads, Head>,
    input: DmTensorView<'_, bf16, Chip, m![2], m![Hidden / 16 # 256], m![Rows, Hidden % 16]>,
) -> (
    Projected<KvHeads, Head, Rows>,
    Projected<KvHeads, Head, Rows>,
) {
    const { assert!(Rows::SIZE > 0 && Rows::SIZE <= 64) };
    let mut staged: Input<KvHeads, Rows> = DmTensor::new();
    // Both clusters contain the complete hidden input before head ownership is selected.
    Contramap::<
        DmTensor<_, _, _, ProjectionSlices<KvHeads>, m![1]>,
        Routed<
            Packets<
                m![Rows, Hidden % 32 / 16],
                m![Hidden % 16],
                m![Hidden % 16],
                m![Rows],
                m![Hidden % 16],
            >,
        >,
    >::new()
    .forward(
        &mut *device,
        (
            unsafe {
                input.reshape::<Chip, Cluster<KvHeads>, m![Hidden / 16], m![Rows, Hidden % 16]>()
            },
            SwitchConfig::TransposedBroadcast1 {
                slice1: 128,
                slice0: 2,
            },
            staged.view_mut(),
        ),
    );
    let lanes: Lanes<KvHeads, Rows> =
        Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new().forward(device, staged.view());
    let mut result: Projected<KvHeads, Head, Rows> = DmTensor::new();
    Fold::<
        { Monoid::Sum },
        DmTensor<bf16, _, _, Reduced<KvHeads, Head>, m![1]>,
        Products<
            Packets<m![Head % 16, KvHeads % 2, Head / 16, Hidden % 32 / 16], m![Hidden % 16]>,
            Packets<m![Head % 16, KvHeads % 2, Head / 16, Hidden % 32 / 16], m![Hidden % 16]>,
            Packets<m![Head % 16, KvHeads % 2, Head / 16, { Groups<Rows> }], m![Hidden % 32]>,
            Packets<m![Head % 16, KvHeads % 2, Head / 16, { Groups<Rows> }], m![1]>,
            Packets<
                m![Head % 16, KvHeads % 2, Head / 16, { Groups<Rows> }],
                m![{ Layout<Rows>::Lanes } # 8],
            >,
        >,
    >::products(
        Stay,
        LaneMode::Interleaved,
        Between::<m![Head % 2, { Groups<Rows> }]>::new(),
    )
    .forward(&mut *device, (key.view(), &lanes, result.view_mut()));
    let mut output: Projected<KvHeads, Head, Rows> = DmTensor::new();
    Fold::<
        { Monoid::Sum },
        DmTensor<bf16, _, _, Reduced<KvHeads, Head>, m![1]>,
        Products<
            Packets<m![Head % 16, KvHeads % 2, Head / 16, Hidden % 32 / 16], m![Hidden % 16]>,
            Packets<m![Head % 16, KvHeads % 2, Head / 16, Hidden % 32 / 16], m![Hidden % 16]>,
            Packets<m![Head % 16, KvHeads % 2, Head / 16, { Groups<Rows> }], m![Hidden % 32]>,
            Packets<m![Head % 16, KvHeads % 2, Head / 16, { Groups<Rows> }], m![1]>,
            Packets<
                m![Head % 16, KvHeads % 2, Head / 16, { Groups<Rows> }],
                m![{ Layout<Rows>::Lanes } # 8],
            >,
        >,
    >::products(
        Stay,
        LaneMode::Interleaved,
        Between::<m![Head % 2, { Groups<Rows> }]>::new(),
    )
    .forward(&mut *device, (value.view(), &lanes, output.view_mut()));
    (result, output)
}

pub(super) fn load<KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    weights: Packed<'_, KvHeads, Head>,
    part: usize,
) -> Weight<KvHeads, Head> {
    let in_dm: DmTensor<
        bf16,
        Chip,
        Cluster<KvHeads>,
        m![
            KvHeads % 4 / 2,
            Hidden / 128,
            KvHeads % 2,
            QkvRows = 1,
            Head / 64
        ],
        m![Head % 64, Hidden % 128],
    > = weights
        .tile::<m![QkvRows], 1, m![KvHeads, QkvRows = 1 # 6, Head, Hidden]>(part)
        .to_dm(&mut device.tdma);
    // Removing the singleton projection preserves each coefficient's physical address.
    let in_dm = unsafe {
        in_dm.reshape::<
            Chip, Cluster<KvHeads>, m![KvHeads % 4 / 2, Hidden / 128, KvHeads % 2, Head / 64],
            m![Head % 64, Hidden % 128],
        >()
    };
    let mut weight: Weight<KvHeads, Head> = DmTensor::new();
    Contramap::<
        DmTensor<_, _, _, ProjectionSlices<KvHeads>, m![1]>,
        Routed<
            Packets<
                m![Head % 64, KvHeads % 2, Head / 64, Hidden % 32 / 16],
                m![Hidden % 16],
                m![Hidden % 16],
                m![Head % 64, Hidden % 128 / 32],
                m![Hidden % 32],
            >,
        >,
    >::new()
    .forward(
        &mut *device,
        (
            in_dm.view(),
            Through::<m![Head % 64, KvHeads % 2, Head / 64]>::new(SwitchConfig::InterTranspose {
                slice1: 4,
                slice0: 1,
                time0: 1,
            }),
            weight.view_mut(),
        ),
    );
    weight
}
