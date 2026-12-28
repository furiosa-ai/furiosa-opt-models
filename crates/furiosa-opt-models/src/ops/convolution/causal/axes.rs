//! Compile-time tiling axes, framed row axes, and DM/TRF layout aliases for causal 1D convolutions.

use core::marker::PhantomData;
use core::mem;

use furiosa_opt_std::prelude::*;

use crate::specialize::{SLICES, TRF};
use crate::tensor::parallel::Chip;

axes![
    Half = 2,
    Tap2 = 2,
    Tap3 = 3,
    Tap7 = 7,
    GateUpSplit = 2,
    SwiGluSplits = 8,
    Out8 = 8,
    Win14 = 14,
    OutRow240 = 240,
    OutExt246 = 246,
    OutGroups30 = 30,
    Row3 = 3,
    Four = 4,
    Pad8 = 8,
    Pad16 = 16,
    Pad32 = 32,
    Pad128 = 128,
    Pad160 = 160,
    Pad480 = 480,
    CopyTile24 = 24,
    CopyTile32 = 32
];

const REGISTER: usize = TRF / mem::size_of::<bf16>();

macro_rules! def_axis {
    ($(#[$meta:meta])* $vis:vis struct $name:ident<$($t:ident),+> = $size:expr;) => {
        $(#[$meta])*
        #[derive(Clone, Debug)]
        $vis struct $name<$($t),+>(PhantomData<($($t,)+)>);
        impl<$($t: AxisName),+> AxisName for $name<$($t),+> {
            const NAME: Ident = Ident::new(stringify!($name));
            const SIZE: usize = $size;
        }
    };
    ($(#[$meta:meta])* $vis:vis struct $name:ident<$($t:ident),+; const $c:ident: usize $(= $def:literal)?> = $size:expr;) => {
        $(#[$meta])*
        #[derive(Clone, Debug)]
        $vis struct $name<$($t,)+ const $c: usize $(= $def)?>(PhantomData<($($t,)+)>);
        impl<$($t: AxisName,)+ const $c: usize> AxisName for $name<$($t,)+ $c> {
            const NAME: Ident = Ident::new(stringify!($name));
            const SIZE: usize = $size;
        }
    };
    ($(#[$meta:meta])* $vis:vis struct $name:ident<; $(const $c:ident: usize),+> = $size:expr;) => {
        $(#[$meta])*
        #[derive(Clone, Debug)]
        $vis struct $name<$(const $c: usize),+>;
        impl<$(const $c: usize),+> AxisName for $name<$($c),+> {
            const NAME: Ident = Ident::new(stringify!($name));
            const SIZE: usize = $size;
        }
    };
}

def_axis!(
    /// Largest divisor of `R::SIZE` whose `[chunk, W::SIZE]` FP32 VRF tile fits `MAX_FLOATS`.
    pub(super) struct VrfChunk<R, W; const MAX_FLOATS: usize> = fit_vrf_chunk(R::SIZE, W::SIZE, MAX_FLOATS);
);
def_axis!(
    /// Number of `VrfChunk` groups partitioning `R::SIZE`.
    pub(super) struct VrfGroups<R, W; const MAX_FLOATS: usize> = R::SIZE / VrfChunk::<R, W, MAX_FLOATS>::SIZE;
);
def_axis!(
    /// Cluster-count axis (`2` for 8-PE dual-cluster, `1` for 4-PE single-cluster).
    pub struct ClusterOf<; const CL: usize> = {
        assert!(CL == 1 || CL == 2, "CL must be 1 (4-PE) or 2 (8-PE)");
        CL
    };
);
def_axis!(
    /// Extended DM row axis `H + RW` holding causal halo rows followed by per-slice body rows.
    pub struct ExtRow7<; const H: usize, const RW: usize> = H + RW;
);
def_axis!(
    /// Input channel chunk per slice.
    pub struct InPart<In> = fit_in_part(In::SIZE);
);
def_axis!(
    /// Output channels computed per slice for one tap.
    pub struct OutBlock<In, Out> = fit_out_block(
        Out::SIZE,
        InPart::<In>::SIZE,
        if InPart::<In>::SIZE >= 64
            && !(In::SIZE == 1024 && Out::SIZE == 6144)
            && !(In::SIZE == 4096 && Out::SIZE == 2048)
            && !(In::SIZE == 2048 && Out::SIZE == 4096)
        { REGISTER / 2 } else { REGISTER },
    );
);
def_axis!(
    /// Rows computed per slice within one cluster's `Tile` rows.
    pub struct RowGroup<In, Out, Tile> =
        fit_row_group(In::SIZE, Out::SIZE, Tile::SIZE, InPart::<In>::SIZE, OutBlock::<In, Out>::SIZE);
);
def_axis!(
    /// Number of sequential `(CL * Tile)` tiles in `R`.
    pub struct Tiles<R, Tile; const CL: usize = 2> = {
        assert!(R::SIZE.is_multiple_of(CL * Tile::SIZE), "rows must divide into whole cluster tiles");
        R::SIZE / (CL * Tile::SIZE)
    };
);
def_axis!(
    /// Fixed 48-channel input partition for grouped 7-tap causal convolutions.
    pub struct InPart7<In> = {
        assert!(In::SIZE.is_multiple_of(48) && (In::SIZE / 48).is_power_of_two(), "In must be a power-of-two multiple of 48");
        48
    };
);

macro_rules! define_tap7_axes {
    ($ob:ident, $rg:ident, $taps:ty) => {
        def_axis!(pub struct $ob<In, Out> = fit_out_block(Out::SIZE, <$taps as AxisName>::SIZE * InPart7::<In>::SIZE, REGISTER););
        def_axis!(pub struct $rg<In, Out, Tile> = fit_row_group(In::SIZE, Out::SIZE, Tile::SIZE, InPart7::<In>::SIZE, $ob::<In, Out>::SIZE););
    };
}

define_tap7_axes!(OutBlock7, RowGroup7, Tap3);
define_tap7_axes!(OutBlock7Full, RowGroup7Full, Tap7);

def_axis!(
    /// Wave count for fused final output head (`OutRow240 = 240` samples/slice).
    pub struct OutWaves<R; const CL: usize = 2> = fit_out_waves(R::SIZE, CL);
);
def_axis!(
    /// Active slice count per wave for fused final output head.
    pub struct OutSlices<R; const CL: usize = 2> = {
        let slices = (R::SIZE / (CL * OutRow240::SIZE)) / OutWaves::<R, CL>::SIZE;
        assert!(slices <= SLICES && slices.is_power_of_two());
        slices
    };
);
def_axis!(
    /// Framed HBM row axis `R + PAD` for single-launch 4-PE scratch buffers.
    pub struct FramedAxis<R; const PAD: usize> = R::SIZE + PAD;
);
def_axis!(
    /// Quotient axis `A / B` used for framed outer-dimension metadata.
    pub struct DivAxis<A, B> = {
        assert!(A::SIZE.is_multiple_of(B::SIZE));
        A::SIZE / B::SIZE
    };
);
def_axis!(
    /// Half of `OutBlock<In, DoubleOut>` for fused `[gate, up]` SwiGLU projections.
    pub struct HalfOutBlock<In, DoubleOut> = OutBlock::<In, DoubleOut>::SIZE / 2;
);

macro_rules! define_group_aliases {
    (
        in_part: $in_part:ident => ($part:ident, $chunks:ident, $part_in:ident, $sub_k:ident);
        groups: [$(($ob:ident, $rg:ident => $block:ident, $rows:ident, $within:ident, $blocks:ident, $lanes:ident, $slices:ident, $reduced:ident, $row:ident)),+ $(,)?]
    ) => {
        pub(super) type $part<In> = Symbol<$in_part<In>>;
        pub(super) type $chunks<In> = m![In / ({ $part<In> })];
        pub(super) type $part_in<In> = m![In % ({ $part<In> })];
        pub(super) type $sub_k<In> = m![In % ({ $part<In> }) / 16];
        $(
            pub(super) type $block<In, Out> = Symbol<$ob<In, Out>>;
            pub(super) type $rows<In, Out, Tile> = Symbol<$rg<In, Out, Tile>>;
            pub(super) type $within<In, Out> = m![Out % ({ $block<In, Out> })];
            pub(super) type $blocks<In, Out> = m![Out / ({ $block<In, Out> })];
            pub(super) type $lanes<In, Out> = m![{ $within<In, Out> } / 8];
            pub(super) type $slices<In, Out, Tile> = m![[Tile / ({ $rows<In, Out, Tile> }), { $blocks<In, Out> }, { $chunks<In> }] # 256];
            pub(super) type $reduced<In, Out, Tile> = m![[Tile / ({ $rows<In, Out, Tile> }), { $blocks<In, Out> }, 1 # ({ $chunks<In> })] # 256];
            pub(super) type $row<In, Out, Tile> = m![Tile % ({ $rows<In, Out, Tile> })];
        )+
    };
}

define_group_aliases!(
    in_part: InPart => (Part, Chunks, PartIn, SubK);
    groups: [(OutBlock, RowGroup => Block, Rows, Within, Blocks, Lanes, Slices, Reduced, Row)]
);
define_group_aliases!(
    in_part: InPart7 => (Part7, Chunks7, PartIn7, SubK7);
    groups: [
        (OutBlock7, RowGroup7 => Block7, Rows7, Within7, Blocks7, Lanes7, Slices7, Reduced7, Row7),
        (OutBlock7Full, RowGroup7Full => Block7Full, Rows7Full, Within7Full, Blocks7Full, Lanes7Full, Slices7Full, Reduced7Full, Row7Full),
    ]
);

pub(super) type Cl<const CL: usize> = Symbol<ClusterOf<CL>>;
pub(super) type Dm<T, const CL: usize, S, E> = DmTensor<T, Chip, m![{ Cl<CL> }], S, E>;
pub(super) type Vrf<T, const CL: usize, S, E> = VrfTensor<T, Chip, m![{ Cl<CL> }], S, E>;
pub(super) type Trf<T, const CL: usize, S, L, E> = TrfTensor<T, Chip, m![{ Cl<CL> }], S, L, E>;
pub(super) type HbmV<'a, T, E> = HbmTensorView<'a, T, Chip, E>;
pub(super) type HbmVMut<'a, T, E> = HbmTensorViewMut<'a, T, Chip, E>;
pub(super) type FlitIn<In> = m![In % 16];
pub(super) type FlitPad<In> = m![In % 16 # 16];
pub(super) type TileCnt<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;
pub(super) type Ext7<const H: usize, const RW: usize> = Symbol<ExtRow7<H, RW>>;
pub(super) type OutSl<R, const CL: usize> = m![{ Symbol<OutSlices<R, CL>> } # 256];
pub(super) type Time<In, Out, Tile> = m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }, { SubK<In> }];
pub(super) type Time2Full<In, Out, Tile> =
    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }, Tap2, { SubK<In> }];
pub(super) type Time7Triple<In, Out, Tile> =
    m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }, Tap3, { SubK7<In> }];
pub(super) type Time7Full<In, Out, Tile> =
    m![{ Row7Full<In, Out, Tile> }, { Lanes7Full<In, Out> }, Tap7, { SubK7<In> }];

const fn fit_vrf_chunk(rows: usize, width: usize, max_floats: usize) -> usize {
    let max_rows = max_floats / width;
    assert!(max_rows >= 1, "even a single row exceeds VRF float budget");
    let mut c = if rows < max_rows { rows } else { max_rows };
    while !rows.is_multiple_of(c) {
        c -= 1;
    }
    c
}

const fn fit_in_part(in_size: usize) -> usize {
    if in_size <= 96 {
        assert!(in_size.is_multiple_of(16), "In must be a multiple of 16");
        in_size
    } else if in_size == 4096 {
        128
    } else if in_size == 3072 {
        96
    } else if in_size == 1280 || in_size == 640 {
        80
    } else if in_size.is_multiple_of(64) && (in_size / 64).is_power_of_two() {
        64
    } else {
        assert!(
            in_size.is_multiple_of(48) && (in_size / 48).is_power_of_two(),
            "In > 96 must be 4096 or a power-of-two multiple of 48 or 64"
        );
        48
    }
}

const fn fit_out_block(out: usize, elem_stride: usize, cap: usize) -> usize {
    assert!(out.is_multiple_of(8));
    let mut block = out;
    while block * elem_stride > cap
        || !out.is_multiple_of(block)
        || !(out / block).is_power_of_two()
    {
        block -= 8;
        assert!(block > 0, "no output block fits TRF");
    }
    block
}

const fn fit_row_group(
    in_size: usize,
    out_size: usize,
    tile_size: usize,
    part: usize,
    block: usize,
) -> usize {
    let chunks = in_size / part;
    assert!(chunks.is_power_of_two());
    let others = (out_size / block) * chunks;
    assert!(
        others <= SLICES,
        "output blocks and input chunks exceed a cluster"
    );
    let mut groups = SLICES / others;
    while !tile_size.is_multiple_of(groups) {
        groups -= 1;
    }
    tile_size / groups
}

const fn fit_out_waves(rows: usize, cl: usize) -> usize {
    assert!(rows.is_multiple_of(cl * OutRow240::SIZE));
    let total = rows / (cl * OutRow240::SIZE);
    let mut slices = 1;
    while slices * 2 <= SLICES && total.is_multiple_of(slices * 2) {
        slices *= 2;
    }
    total / slices
}
