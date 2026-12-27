//! Tensor layouts of the streamed leaves.

use furiosa_opt_std::prelude::*;

use super::*;

pub type Cluster<KvHeads> = m![KvHeads / ({ PerCluster<KvHeads> })];
pub type Q<KvHeads> = m![{ Symbol<Queries<KvHeads>> }];
pub type K<KvHeads> = m![{ Symbol<Keys<KvHeads>> }];
pub type C<Head> = m![{ Symbol<Channels<Head>> }];
pub type B<QAxis, KvHeads> = m![{ Symbol<QueryBlocks<QAxis, KvHeads>> }];
pub type L = m![{ Symbol<Limits> }];
pub type Home<KvHeads> = m![KvHeads % ({ PerCluster<KvHeads> })];
pub type Slices<KvHeads> = m![{ Home<KvHeads> }, { Q<KvHeads> } / 4];
pub type Spread<KvHeads> = m![{ Home<KvHeads> }, { K<KvHeads> } / 4];
pub type Landing<KvHeads> = m![{ Home<KvHeads> }, { K<KvHeads> } / 16, Block / 4];

pub type Landed<R, Chips, KvHeads, Head> =
    DmTensor<R, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, KeyValue, Head]>;
pub type Key<Chips, KvHeads, Head> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Spread<KvHeads>,
    m![Head / 8, { K<KvHeads> } % 4, Head % 8],
>;
pub type Values<Chips, KvHeads, Head> =
    DmTensor<bf16, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, { C<Head> }]>;
pub type Queried<Chips, QAxis, KvHeads, Groups, Head> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ B<QAxis, KvHeads> }, { Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, Head],
>;
pub type BlockRows<QAxis, KvHeads, Groups, Head> = m![
    { B<QAxis, KvHeads> } = 1 # ({ B<QAxis, KvHeads> }),
    { Q<KvHeads> } % 2,
    Groups,
    { Q<KvHeads> } % 4 / 2,
    Head
];
pub type BlockRowsSlot<QAxis, KvHeads, Groups, Head> = m![
    { B<QAxis, KvHeads> } = 1 #{!} ({ B<QAxis, KvHeads> }),
    { Q<KvHeads> } % 2,
    Groups,
    { Q<KvHeads> } % 4 / 2,
    Head
];
pub type QueryRegister<Chips, KvHeads, Groups, Head> = TrfTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups],
    m![{ Q<KvHeads> } % 4 / 2, Head],
>;
pub type Scores<Chips, KvHeads, Groups> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> }],
>;
pub type Excess<Chips, KvHeads> = DmTensor<
    i32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ L }, { Q<KvHeads> } % 4, { K<KvHeads> }],
>;
pub type Hidden<Chips, KvHeads, Groups> = VrfTensor<
    i4,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> }],
>;
pub type Masked<'l, Chips, KvHeads, Groups> = VectorTensor<
    'l,
    { Tu::Main },
    stage::Narrow,
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 4],
    m![{ K<KvHeads> } % 4],
    Fresh,
    { stage::VeOrder::IntraFirst },
    stage::Standalone,
    { stage::Way::Way4 },
>;
pub type Peak<Chips, KvHeads, Groups> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, 1 # 2],
>;
pub type Top<Chips, KvHeads, Groups> = VrfTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, 1 # 2],
>;
pub type Peaks<Chips, QAxis, KvHeads, Groups> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ B<QAxis, KvHeads> }, { Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, 1 # 2],
>;
pub type BlockPeak<QAxis, KvHeads, Groups> = m![
    { B<QAxis, KvHeads> } = 1 # ({ B<QAxis, KvHeads> }),
    { Q<KvHeads> } % 2,
    Groups,
    { Q<KvHeads> } % 4 / 2,
    1 # 2
];
pub type BlockPeakSlot<QAxis, KvHeads, Groups> = m![
    { B<QAxis, KvHeads> } = 1 #{!} ({ B<QAxis, KvHeads> }),
    { Q<KvHeads> } % 2,
    Groups,
    { Q<KvHeads> } % 4 / 2,
    1 # 2
];
pub type Bound<Chips, KvHeads> =
    VrfTensor<i32, Chips, Cluster<KvHeads>, Slices<KvHeads>, m![{ Q<KvHeads> } % 4, 1 # 8]>;
pub type Positions<Chips, KvHeads> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Slices<KvHeads>, m![{ K<KvHeads> }]>;
pub type Spaced<Chips, KvHeads> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4]>;
pub type Placed<Chips, KvHeads> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Slices<KvHeads>, m![{ Q<KvHeads> } % 4]>;
pub type Channelled<Chips, KvHeads, Head> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, Head]>;
pub type Dead<Chips, KvHeads, Head> =
    VrfTensor<i4, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, Head]>;
pub type Weights<Chips, KvHeads, Groups> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> }],
>;
pub type WeightRegister<Chips, KvHeads, Groups> = TrfTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 2, Groups],
    m![{ Q<KvHeads> } % 4 / 2, { K<KvHeads> }],
>;
pub type Product<Chips, KvHeads, Groups, Head> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 4, Groups, { C<Head> }],
>;
pub type Products<Chips, QAxis, KvHeads, Groups, Head> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ B<QAxis, KvHeads> }, { Q<KvHeads> } % 4, Groups, { C<Head> }],
>;
pub type BlockProduct<QAxis, KvHeads, Groups, Head> = m![{ B<QAxis, KvHeads> } = 1 # ({ B<QAxis, KvHeads> }), { Q<KvHeads> } % 4, Groups, { C<Head> }];
pub type BlockProductSlot<QAxis, KvHeads, Groups, Head> = m![
    { B<QAxis, KvHeads> } = 1 #{!} ({ B<QAxis, KvHeads> }),
    { Q<KvHeads> } % 4,
    Groups,
    { C<Head> }
];
pub type Share<Chips, KvHeads, Groups> =
    VrfTensor<f32, Chips, Cluster<KvHeads>, Slices<KvHeads>, m![{ Q<KvHeads> } % 4, Groups, 1 # 8]>;
pub type Normalized<Chips, KvHeads, Groups, Head> =
    DmTensor<bf16, Chips, Cluster<KvHeads>, Slices<KvHeads>, m![{ Q<KvHeads> } % 4, Groups, Head]>;

/// Attended rows as the next projection's codes.
pub type Coded<Chips, KvHeads, Groups, Head> = DmTensor<
    f8e4m3,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![{ Q<KvHeads> } % 4, Groups, Head],
>;
/// [`Coded`] with the rows of each half head side by side.
pub type Grouped<Chips, KvHeads, Groups, Head> = DmTensor<
    f8e4m3,
    Chips,
    Cluster<KvHeads>,
    Slices<KvHeads>,
    m![Groups, Head / 64, { Q<KvHeads> } % 4, Head % 64],
>;
