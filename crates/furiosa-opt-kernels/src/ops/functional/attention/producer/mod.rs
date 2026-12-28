use super::{Chip, geometry};
use crate::Module;
use crate::ops::functional::linear;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::primitives::fold::dot::products::{Between, Plain, Products, Stay, Turned};
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{
    Along, Contramap, Everywhere, Fold, Interleaved, Map, Monoid, Ordered, Packets, Routed,
};
use crate::tensor::Weight;
use crate::tensor::mapping::RowGroups as Layout;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;

type Groups = geometry::QueryGroups<4>;
type Hidden = geometry::Hidden<4096>;
type QkvRows = geometry::HeadRows<6>;

type Cluster<KvHeads> = m![KvHeads / 4];
type QuerySlice<KvHeads, Head> = m![KvHeads % 4, Groups, Head / 32, Hidden / 1024];
type QueryReduced<KvHeads, Head> = m![KvHeads % 4, Groups, Head / 8];

pub(crate) type Query<KvHeads, Head, Rows> =
    DmTensor<bf16, Chip, Cluster<KvHeads>, QueryReduced<KvHeads, Head>, m![Rows, Head % 8]>;

/// Each projection reads the same hidden owner and retains its head coordinates for consumers.
mod key_value;
mod leaves;

type Packed<'a, KvHeads, Head> = HbmTensorView<'a, bf16, Chip, m![KvHeads, QkvRows, Head, Hidden]>;
type QueryWeight<KvHeads, Head> =
    DmTensor<bf16, Chip, Cluster<KvHeads>, QuerySlice<KvHeads, Head>, m![Head % 32, Hidden % 1024]>;

type KeySlice<KvHeads, Head> = m![KvHeads, Head / 4];

pub(crate) type QueryRotated<KvHeads, Head, Rows> =
    DmTensor<bf16, Chip, Cluster<KvHeads>, m![KvHeads % 4, Groups, 1 # 16], m![Rows, Head]>;

type KeyRotated<KvHeads, Head, Rows> =
    DmTensor<bf16, Chip, m![2], m![KvHeads, 1 # 32], m![Rows, Head]>;

fn load_query<KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    weights: Packed<'_, KvHeads, Head>,
) -> QueryWeight<KvHeads, Head> {
    let query: DmTensor<
        bf16,
        Chip,
        Cluster<KvHeads>,
        m![KvHeads % 4, QkvRows = 4, Head / 32, Hidden / 1024],
        m![Head % 32, Hidden % 1024],
    > = weights
        .tile::<m![QkvRows], 4, m![KvHeads, QkvRows = 4 # 6, Head, Hidden]>(0)
        .to_dm(&mut device.tdma);
    // SAFETY: the four selected query rows keep the same cells in the same physical class.
    let query: DmTensor<
        bf16,
        Chip,
        Cluster<KvHeads>,
        QuerySlice<KvHeads, Head>,
        m![Head % 32, Hidden % 1024],
    > = unsafe { query.reshape() };
    query
}

fn contract_query<KvHeads: AxisName, Head: AxisName, Rows: AxisName>(
    device: &mut Device,
    query: &QueryWeight<KvHeads, Head>,
    input: DmTensorView<'_, bf16, Chip, m![2], m![Hidden / 16 # 256], m![Rows, Hidden % 16]>,
) -> Query<KvHeads, Head, Rows> {
    let rows: TrfTensor<
        bf16,
        Chip,
        Cluster<KvHeads>,
        QuerySlice<KvHeads, Head>,
        m![{ Layout<Rows>::Lanes }],
        m![{ linear::Groups<Rows> }, Hidden % 1024],
    > = // SAFETY: both clusters carry the same hidden values; each projection borrows that owner.
Contramap::<
        TrfTensor<_, _, _, QuerySlice<KvHeads, Head>, _, _>,
        Routed<
            Packets<
                m![{ Layout<Rows>::Lanes }, { linear::Groups<Rows> }, Hidden % 1024 / 16],
                m![Hidden % 16],
                m![Hidden % 16],
                m![{ Layout<Rows>::Lanes }, { linear::Groups<Rows> }],
                m![Hidden % 16],
            >,
            Sub,
        >,
    >::new().forward(
        &mut *device,
        (
            unsafe { input.clone().reshape::< Chip, Cluster<KvHeads>, m![Hidden / 16], m![Rows, Hidden % 16], >() },
            SwitchConfig::TransposedBroadcast1 { slice1: 4, slice0: 64 },
        ),
    );
    Fold::<
        { Monoid::Sum },
        DmTensor<bf16, _, _, QueryReduced<KvHeads, Head>, _>,
        Products<
            Packets<m![{ linear::Groups<Rows> }, Head % 32, Hidden % 1024 / 16], m![Hidden % 16]>,
            Packets<m![{ linear::Groups<Rows> }, Head % 32, Hidden % 1024 / 16], m![Hidden % 16]>,
            Packets<m![{ linear::Groups<Rows> }, Head % 32, Hidden % 1024 / 32], m![Hidden % 32]>,
            Packets<m![{ linear::Groups<Rows> }, Head % 32], m![1]>,
            Packets<m![{ linear::Groups<Rows> }, Head % 32], m![{ Layout<Rows>::Lanes } # 8]>,
        >,
    >::products(
        Stay,
        LaneMode::Interleaved,
        Turned::<
            _,
            m![{ linear::Groups<Rows> }, Head % 8 / 4, { Layout<Rows>::Lanes }],
            m![Head % 4],
        >::new(Between::<m![{ linear::Groups<Rows> }, Head % 8]>::new()),
    )
    .forward(&mut *device, (query.view(), &rows, ()))
}

fn normalize<
    Head: AxisName,
    Rows: AxisName,
    Chips: M,
    S: M,
    Reduced: M,
    Part: Count,
    const EPSILON: usize,
    T: Borrow<HbmTensor<bf16, m![1], m![Head]>>,
>(
    device: &mut Device,
    input: &DmTensor<bf16, Chip, Chips, S, m![Rows, Head % ({ Part })]>,
    norm: &RmsNorm<Head, EPSILON, m![1], Weight<m![Head], m![1], T>>,
) -> DmTensor<bf16, Chip, Chips, S, m![Rows, Head % ({ Part })]> {
    type Order<Head, Rows, Part> =
        Packets<m![Rows], m![Head % ({ Part }) # 8], m![Head % ({ Part })]>;
    let mean: DmTensor<f32, Chip, Chips, Reduced, m![Rows, 1 # 8]> = if const { Part::SIZE == 4 } {
        Fold::<
            { Monoid::Sum },
            DmTensor<f32, Chip, Chips, Reduced, m![Rows, 1 # 8]>,
            Along<Head, Order<Head, Rows, Part>, m![Rows], m![1 # 8], Everywhere>,
        >::on(
            Main,
            |x| x.first().square(),
            |sum| {
                sum.div(const { Head::SIZE as f32 }).pad().plus(
                    const { f32::from_bits(EPSILON as u32) / (Head::SIZE / Part::SIZE) as f32 },
                )
            },
        )
        .forward(device, input.view())
    } else {
        Fold::<
            { Monoid::Sum },
            DmTensor<f32, Chip, Chips, Reduced, m![Rows, 1 # 8]>,
            Along<Head, Order<Head, Rows, Part>, m![Rows], m![1 # 8], Everywhere>,
        >::on(
            Main,
            |x| x.narrow().square(),
            |sum| {
                sum.div(const { Head::SIZE as f32 }).pad().plus(
                    const { f32::from_bits(EPSILON as u32) / (Head::SIZE / Part::SIZE) as f32 },
                )
            },
        )
        .forward(device, input.view())
    };
    // SAFETY: the all-reduced statistic occupies every feature slice of its own head.
    let mean: DmTensor<f32, Chip, Chips, S, m![Rows, 1 # 8]> = unsafe { mean.reshape() };
    let inverse: VrfTensor<f32, Chip, Chips, S, m![Rows, 1 # 8]> =
        Map::<VrfTensor<f32, _, _, _, _>, Packets<m![Rows], m![1 # 8]>>::on(Sub, |x| {
            x.first().rsqrt().pad()
        })
        .forward(&mut *device, mean.view());
    let weight: DmTensor<bf16, Chip, Chips, S, m![Head % ({ Part })]> =
        norm.weight().tensor().to_dm(&mut device.tdma);
    let weight: VrfTensor<f32, Chip, Chips, S, m![Rows, Head % ({ Part }) # 8]> =
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, weight.view());
    if const { Part::SIZE == 4 } {
        Map::<DmTensor<bf16, Chip, Chips, S, m![Rows, Head % ({ Part })]>, Order<Head, Rows, Part>>::on(
            Main,
            |x| x.first().mul(&inverse).mul1(&weight).pad(),
        )
        .forward(device, input.view())
    } else {
        Map::<DmTensor<bf16, Chip, Chips, S, m![Rows, Head % ({ Part })]>, Order<Head, Rows, Part>>::on(
            Main,
            |x| x.narrow().mul(&inverse).mul1(&weight).widen(),
        )
        .forward(device, input.view())
    }
}

fn rotate<Head: AxisName, Rows: AxisName, Chips: M, S: M, Table: M>(
    device: &mut Device,
    input: &DmTensor<bf16, Chip, Chips, S, m![Rows, Head]>,
    low: HbmTensorView<'_, bf16, Chip, Table>,
    high: HbmTensorView<'_, bf16, Chip, Table>,
) -> DmTensor<bf16, Chip, Chips, S, m![Rows, Head]> {
    use crate::ops::functional::rotary::{Half, OutputHalf, Row};

    let low: DmTensor<bf16, Chip, Chips, S, m![Rows, Head]> = low.to_dm(&mut device.tdma);
    let high: DmTensor<bf16, Chip, Chips, S, m![Rows, Head]> = high.to_dm(&mut device.tdma);
    // SAFETY: each head is its output half followed by its feature within that half.
    let low =
        unsafe { low.reshape::<Chip, Chips, S, m![Rows, OutputHalf, { Symbol<Row<Head>> }]>() };
    let high =
        unsafe { high.reshape::<Chip, Chips, S, m![Rows, OutputHalf, { Symbol<Row<Head>> }]>() };
    let coefficient: TrfTensor<
        bf16,
        Chip,
        Chips,
        S,
        m![OutputHalf],
        m![Rows, { Symbol<Row<Head>> } / 32, Half, { Symbol<Row<Head>> } % 32],
    > = Contramap::<
        TrfTensor<_, _, _, _, _, _>,
        Ordered<
            Interleaved<
                Half,
                Packets<
                    m![
                        OutputHalf,
                        Rows,
                        { Symbol<Row<Head>> } / 32,
                        Half,
                        { Symbol<Row<Head>> } % 32 / 16
                    ],
                    m![{ Symbol<Row<Head>> } % 16],
                >,
            >,
            Sub,
        >,
    >::new()
    .forward(device, (low.view(), high.view()));
    // SAFETY: the two input halves retain their original order and physical class.
    let input = unsafe {
        input
            .view()
            .reshape::<Chip, Chips, S, m![Rows, Half, { Symbol<Row<Head>> }]>()
    };
    let rotated: DmTensor<
        bf16,
        Chip,
        Chips,
        S,
        m![Rows, OutputHalf, { Symbol<Row<Head>> }],
    > = Fold::<
        { Monoid::Sum },
        DmTensor<bf16, _, _, _, _>,
        Products<
            Packets<
                m![Rows, { Symbol<Row<Head>> } / 32, Half, { Symbol<Row<Head>> } % 32 / 16],
                m![{ Symbol<Row<Head>> } % 16],
            >,
            Packets<
                m![Rows, { Symbol<Row<Head>> } / 32, Half, { Symbol<Row<Head>> } % 32 / 16],
                m![{ Symbol<Row<Head>> } % 16],
            >,
            Packets<m![Rows, { Symbol<Row<Head>> } / 32, Half], m![{ Symbol<Row<Head>> } % 32]>,
            Packets<m![Rows, { Symbol<Row<Head>> } / 32], m![{ Symbol<Row<Head>> } % 32]>,
            Packets<
                m![Rows, { Symbol<Row<Head>> } / 32, OutputHalf, { Symbol<Row<Head>> } % 32 / 8],
                m![{ Symbol<Row<Head>> } % 8],
            >,
        >,
    >::products(Stay, LaneMode::Sequential, Plain).forward(&mut *device, (input, &coefficient, ()));
    // SAFETY: each output half and feature become the original contiguous head index.
    unsafe { rotated.reshape() }
}
