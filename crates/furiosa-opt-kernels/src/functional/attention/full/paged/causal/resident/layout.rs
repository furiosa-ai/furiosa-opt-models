//! Tensor layouts of the resident leaves.

use furiosa_opt_std::prelude::*;

use super::*;

pub type Cluster<KvHeads> = m![KvHeads / 2];
pub type Slices = m![Queries / { TILE_ROWS }, Keys / { SLICE_KEYS }];
pub type Row = m![Queries % 16];
pub type RowPair = m![Queries % 16 / 2];
pub type RowGroup = m![Queries % { TILE_ROWS } / 16];
pub type QuerySlices<Groups> = m![Queries / { TILE_ROWS }, { RowGroup }, Groups];
pub type Ch<Head> = m![{ Symbol<Channel<Head>> }];
pub type QB<All> = m![{ Symbol<QueryBlocks<All>> }];
pub type RawElement<KvHeads, Head> = m![
    Keys % { SLICE_KEYS } / Block,
    Block,
    KeyValue,
    KvHeads % 2,
    Head
];

pub type Landed<Chips, KvHeads, Head> = DmTensor<
    f8e4m3,
    Chips,
    Cluster<KvHeads>,
    m![8, Keys / { SLICE_KEYS }],
    RawElement<KvHeads, Head>,
>;
pub type Key<Chips, KvHeads, Head> =
    DmTensor<bf16, Chips, Cluster<KvHeads>, Slices, m![KvHeads % 2, Keys % { SLICE_KEYS }, Head]>;
pub type Transposed<Chips, KvHeads, Head> =
    DmTensor<f8e4m3, Chips, Cluster<KvHeads>, Slices, m![KvHeads % 2, Head, Keys % { SLICE_KEYS }]>;
pub type Value<Chips, KvHeads, Head> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![KvHeads % 2, { Ch<Head> }, Keys % { SLICE_KEYS }],
>;
pub type KeyRegister<Chips, KvHeads, Head> = TrfTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Keys % 8],
    m![
        Keys % { SLICE_KEYS } / 16,
        Head / 16,
        Keys % 16 / 8,
        Head % 16
    ],
>;
pub type ValueRegister<Chips, KvHeads, Head> = TrfTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![{ Ch<Head> } % 8],
    m![{ Ch<Head> } / 16, Keys % { SLICE_KEYS } / 16, { Ch<Head> } % 16 / 8, Keys % 16],
>;
pub type SampleRegister<Chips, KvHeads, Head> = TrfTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Keys % 8],
    m![Head / 16, Keys % 16 / 8, Head % 16],
>;
pub type Sample<Chips, KvHeads, Groups> =
    DmTensor<bf16, Chips, Cluster<KvHeads>, Slices, m![Groups, Queries % { TILE_ROWS }, Keys % 16]>;
pub type Query<Chips, KvHeads, Groups, Head> =
    DmTensor<bf16, Chips, Cluster<KvHeads>, QuerySlices<Groups>, m![{ Row }, Head]>;
pub type Scores<Chips, KvHeads, Groups> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Groups, Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
>;
pub type ExcessI32<Chips, KvHeads> = DmTensor<
    i32,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
>;
pub type Tags<Chips, KvHeads> = VrfTensor<
    i4,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
>;
pub type Peak<Chips, KvHeads, Groups> =
    DmTensor<f32, Chips, Cluster<KvHeads>, Slices, m![Groups, Queries % { TILE_ROWS }, 1 # 2]>;
pub type Top<Chips, KvHeads> =
    VrfTensor<f32, Chips, Cluster<KvHeads>, Slices, m![Queries % { TILE_ROWS }, 1 # 2]>;
pub type Base<Chips, KvHeads, Groups> =
    VrfTensor<f32, Chips, Cluster<KvHeads>, Slices, m![Groups, Queries % { TILE_ROWS }, 1 # 2]>;
pub type KeyPos<Chips, KvHeads> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Keys % { SLICE_KEYS }]>;
pub type RowPos<Chips, KvHeads> =
    DmTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Queries % { TILE_ROWS }]>;
pub type Weights<Chips, KvHeads, Groups> = DmTensor<
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![
        KvHeads % 2,
        Groups,
        Queries % { TILE_ROWS },
        Keys % { SLICE_KEYS }
    ],
>;
pub type Operand<Chips, KvHeads, Groups> =
    VrfTensor<f32, Chips, Cluster<KvHeads>, QuerySlices<Groups>, m![KvHeads % 2, { Row }, 1 # 8]>;
pub type Output<Chips, KvHeads, Groups, Head> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    QuerySlices<Groups>,
    m![KvHeads % 2, { Row }, { Ch<Head> }],
>;
pub type Products<Chips, All, KvHeads, Groups, Head> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    QuerySlices<Groups>,
    m![{ QB<All> }, KvHeads % 2, { Row }, { Ch<Head> }],
>;
pub type Bases<Chips, All, KvHeads, Groups> = DmTensor<
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![{ QB<All> }, KvHeads % 2, Groups, Queries % { TILE_ROWS }, 1 # 2],
>;

pub type Masked<'l, Chips, KvHeads> = VectorTensor<
    'l,
    { Tu::Main },
    stage::Narrow,
    f32,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 4],
    m![Keys % 4],
    Fresh,
    { stage::VeOrder::IntraFirst },
    stage::Standalone,
    { stage::Way::Way4 },
>;

/// Attended rows as the next projection's codes.
pub type Coded<Chips, KvHeads, Groups, Head> =
    DmTensor<f8e4m3, Chips, Cluster<KvHeads>, QuerySlices<Groups>, m![KvHeads % 2, { Row }, Head]>;
/// [`Coded`] with the rows of each half head side by side.
pub type Grouped<Chips, KvHeads, Groups, Head> = DmTensor<
    f8e4m3,
    Chips,
    Cluster<KvHeads>,
    QuerySlices<Groups>,
    m![KvHeads % 2, Head / 64, { Row }, Head % 64],
>;
