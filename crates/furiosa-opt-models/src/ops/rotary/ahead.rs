//! Prefetch rotary coefficient rows alongside the Q/K tiles that consume them.

use furiosa_opt_std::prelude::*;

use super::{
    CoefficientRows, Lines, OutputHalf, RotateTile, Rotation, Row, TileCoefficients,
    rotate_tile_view, tiles,
};
use crate::Op;
use crate::tensor::live::Live;

axes![MacroSub = 4, Macro1024 = 1024];

type LandedTable<Width, Head, Chips> = DmTensor<
    bf16,
    Chips,
    tiles::Half<Width, Head>,
    tiles::Slices<Width, Head>,
    m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> }],
>;

pub(super) fn write_live<Head: AxisName, Width: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    (input, rotation): (
        Live<
            (
                &HbmTensor<bf16, Chips, m![R, Width]>,
                &HbmTensor<bf16, Chips, m![R, Width]>,
            ),
            R,
        >,
        &Rotation<Head, Chips, R>,
    ),
    output: (
        &mut HbmTensor<bf16, Chips, m![R, Width]>,
        &mut HbmTensor<bf16, Chips, m![R, Width]>,
    ),
) -> Live<(), R> {
    type Tile<W, H, C> = tiles::Tile<bf16, W, H, C, tiles::Rows<W, H>>;
    type Landing<W, H, C> = (
        (Tile<W, H, C>, Tile<W, H, C>),
        (LandedTable<W, H, C>, LandedTable<W, H, C>),
    );
    let interval = input.with(());
    let (first_tile, count) = interval.groups::<tiles::Strip<Width, Head>>();
    if count == 0 {
        return interval;
    }
    let (query, key) = *input.value();
    let table = |device: &mut Device,
                 coefficients: &CoefficientRows<R, Head, Chips>,
                 at: usize,
                 landed: &mut LandedTable<Width, Head, Chips>| {
        // SAFETY: the checked interval stays in R; each tile is one complete row group.
        unsafe {
            coefficients.view().reshape::<Chips, m![{ tiles::S<R, Width, Head> }, { tiles::T<Width, Head> }, OutputHalf, { Symbol<Row<Head>> }]>()
        }
        .tile::<m![{ tiles::S<R, Width, Head> }], 1, m![{ tiles::S<R, Width, Head> } = 1 # ({ tiles::S<R, Width, Head> }), { tiles::T<Width, Head> }, OutputHalf, { Symbol<Row<Head>> }]>(at)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    };
    let land = |device: &mut Device, at: usize, landing: &mut Landing<Width, Head, Chips>| {
        tiles::Layout::<R, Width, Head, Chips>::to_dm(query, device, at, &mut landing.0.0);
        tiles::Layout::<R, Width, Head, Chips>::to_dm(key, device, at, &mut landing.0.1);
        table(device, &rotation.low, at, &mut landing.1.0);
        table(device, &rotation.high, at, &mut landing.1.1);
    };
    let operand = |device: &mut Device,
                   landed: &LandedTable<Width, Head, Chips>|
     -> TileCoefficients<Width, Head, Chips> {
        device.sub.begin(landed.view())
            .fetch::<m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 16], m![{ Symbol<Row<Head>> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 8], m![{ Symbol<Row<Head>> } % 8]>()
            .to_vrf()
    };
    let rotate =
        |device: &mut Device,
         landing: &Landing<Width, Head, Chips>,
         outputs: &mut (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>)| {
            let coefficients = (operand(device, &landing.1.0), operand(device, &landing.1.1));
            RotateTile::<Head>(core::marker::PhantomData)
                .forward(device, (&landing.0.0, &coefficients, &mut outputs.0));
            RotateTile::<Head>(core::marker::PhantomData)
                .forward(device, (&landing.0.1, &coefficients, &mut outputs.1));
        };
    let (rotated_query, rotated_key) = output;
    let mut store = |device: &mut Device,
                     rotated: &(Tile<Width, Head, Chips>, Tile<Width, Head, Chips>),
                     at: usize| {
        tiles::Layout::<R, Width, Head, Chips>::store(rotated_query, device, &rotated.0, at);
        tiles::Layout::<R, Width, Head, Chips>::store(rotated_key, device, &rotated.1, at);
    };
    let mut first: Landing<Width, Head, Chips> = (
        (DmTensor::new(), DmTensor::new()),
        (DmTensor::new(), DmTensor::new()),
    );
    let mut second: Landing<Width, Head, Chips> = (
        (DmTensor::new(), DmTensor::new()),
        (DmTensor::new(), DmTensor::new()),
    );
    let mut kept: (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>) =
        (DmTensor::new(), DmTensor::new());
    let mut held: (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>) =
        (DmTensor::new(), DmTensor::new());
    land(device, first_tile, &mut first);
    if count > 1 {
        land(device, first_tile + 1, &mut second);
    }
    for pair in 0..count / 2 {
        let at = 2 * pair;
        rotate(device, &first, &mut kept);
        land(device, first_tile + (at + 2).min(count - 1), &mut first);
        store(device, &kept, first_tile + at);
        rotate(device, &second, &mut held);
        land(device, first_tile + (at + 3).min(count - 1), &mut second);
        store(device, &held, first_tile + at + 1);
    }
    if count % 2 == 1 {
        rotate(device, &first, &mut kept);
        store(device, &kept, first_tile + count - 1);
    }
    interval
}

pub(super) fn rotate_dm_tile<Head: AxisName, Width: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    input: &tiles::Tile<bf16, Width, Head, Chips, tiles::Rows<Width, Head>>,
    rotation: &Rotation<Head, Chips, R>,
    at: usize,
    output: &mut tiles::Tile<bf16, Width, Head, Chips, tiles::Rows<Width, Head>>,
) {
    let mut low: LandedTable<Width, Head, Chips> = DmTensor::new();
    let mut high: LandedTable<Width, Head, Chips> = DmTensor::new();
    let land_table = |device: &mut Device,
                      coefficients: &CoefficientRows<R, Head, Chips>,
                      landed: &mut LandedTable<Width, Head, Chips>| {
        // SAFETY: `at` names one complete strip within `R`.
        unsafe {
            coefficients.view().reshape::<Chips, m![{ tiles::S<R, Width, Head> }, { tiles::T<Width, Head> }, OutputHalf, { Symbol<Row<Head>> }]>()
        }
        .tile::<m![{ tiles::S<R, Width, Head> }], 1, m![{ tiles::S<R, Width, Head> } = 1 # ({ tiles::S<R, Width, Head> }), { tiles::T<Width, Head> }, OutputHalf, { Symbol<Row<Head>> }]>(at)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    };
    land_table(device, &rotation.low, &mut low);
    land_table(device, &rotation.high, &mut high);
    let operand = |device: &mut Device,
                   landed: &LandedTable<Width, Head, Chips>|
     -> TileCoefficients<Width, Head, Chips> {
        device.sub.begin(landed.view())
            .fetch::<m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 16], m![{ Symbol<Row<Head>> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 8], m![{ Symbol<Row<Head>> } % 8]>()
            .to_vrf()
    };
    let coefficients = (operand(device, &low), operand(device, &high));
    RotateTile::<Head>(core::marker::PhantomData).forward(device, (input, &coefficients, output));
}

/// Fuses Q/K head normalization and rotary embedding on shared DM tiles with zero HBM spill.
#[allow(clippy::type_complexity)]
pub(crate) fn norm_and_rotate_live<Head: AxisName, Width: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    input: Live<
        (
            &HbmTensor<bf16, Chips, m![R, Width]>,
            &HbmTensor<bf16, Chips, m![R, Width]>,
        ),
        R,
    >,
    norms: (
        &tiles::Normalize<Width, Head, Chips>,
        &tiles::Normalize<Width, Head, Chips>,
    ),
    rotation: &Rotation<Head, Chips, R>,
    output: (
        &mut HbmTensor<bf16, Chips, m![R, Width]>,
        &mut HbmTensor<bf16, Chips, m![R, Width]>,
    ),
) -> Live<(), R> {
    use tiles::Pass as _;
    type Tile<W, H, C> = tiles::Tile<bf16, W, H, C, tiles::Rows<W, H>>;
    type Landing<W, H, C> = (
        (Tile<W, H, C>, Tile<W, H, C>),
        (LandedTable<W, H, C>, LandedTable<W, H, C>),
    );
    let interval = input.with(());
    let (first_tile, count) = interval.groups::<tiles::Strip<Width, Head>>();
    if count == 0 {
        return interval;
    }
    let (query, key) = *input.value();
    let table = |device: &mut Device,
                 coefficients: &CoefficientRows<R, Head, Chips>,
                 at: usize,
                 landed: &mut LandedTable<Width, Head, Chips>| {
        // SAFETY: the checked interval stays in R; each tile is one complete row group.
        unsafe {
            coefficients.view().reshape::<Chips, m![
                { tiles::S<R, Width, Head> },
                { tiles::T<Width, Head> },
                OutputHalf,
                { Symbol<Row<Head>> }
            ]>()
        }
        .tile::<m![{ tiles::S<R, Width, Head> }], 1, m![
            { tiles::S<R, Width, Head> } = 1 # ({ tiles::S<R, Width, Head> }),
            { tiles::T<Width, Head> },
            OutputHalf,
            { Symbol<Row<Head>> }
        ]>(at)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    };
    let land = |device: &mut Device, at: usize, landing: &mut Landing<Width, Head, Chips>| {
        tiles::Layout::<R, Width, Head, Chips>::to_dm(query, device, at, &mut landing.0.0);
        tiles::Layout::<R, Width, Head, Chips>::to_dm(key, device, at, &mut landing.0.1);
        table(device, &rotation.low, at, &mut landing.1.0);
        table(device, &rotation.high, at, &mut landing.1.1);
    };
    let operand = |device: &mut Device,
                   landed: &LandedTable<Width, Head, Chips>|
     -> TileCoefficients<Width, Head, Chips> {
        device
            .sub
            .begin(landed.view())
            .fetch::<m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 16], m![{ Symbol<Row<Head>> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 8], m![{ Symbol<Row<Head>> } % 8]>()
            .to_vrf()
    };
    let mut norm_q: Tile<Width, Head, Chips> = DmTensor::new();
    let mut norm_k: Tile<Width, Head, Chips> = DmTensor::new();
    let mut process =
        |device: &mut Device,
         landing: &Landing<Width, Head, Chips>,
         outputs: &mut (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>)| {
            norms.0.apply(device, &landing.0.0, 0, &mut norm_q);
            norms.1.apply(device, &landing.0.1, 0, &mut norm_k);
            let coefficients = (operand(device, &landing.1.0), operand(device, &landing.1.1));
            RotateTile::<Head>(core::marker::PhantomData)
                .forward(device, (&norm_q, &coefficients, &mut outputs.0));
            RotateTile::<Head>(core::marker::PhantomData)
                .forward(device, (&norm_k, &coefficients, &mut outputs.1));
        };
    let (rotated_query, rotated_key) = output;
    let mut store = |device: &mut Device,
                     rotated: &(Tile<Width, Head, Chips>, Tile<Width, Head, Chips>),
                     at: usize| {
        tiles::Layout::<R, Width, Head, Chips>::store(rotated_query, device, &rotated.0, at);
        tiles::Layout::<R, Width, Head, Chips>::store(rotated_key, device, &rotated.1, at);
    };
    let mut first: Landing<Width, Head, Chips> = (
        (DmTensor::new(), DmTensor::new()),
        (DmTensor::new(), DmTensor::new()),
    );
    let mut second: Landing<Width, Head, Chips> = (
        (DmTensor::new(), DmTensor::new()),
        (DmTensor::new(), DmTensor::new()),
    );
    let mut kept: (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>) =
        (DmTensor::new(), DmTensor::new());
    let mut held: (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>) =
        (DmTensor::new(), DmTensor::new());
    land(device, first_tile, &mut first);
    if count > 1 {
        land(device, first_tile + 1, &mut second);
    }
    for pair in 0..count / 2 {
        let at = 2 * pair;
        process(device, &first, &mut kept);
        land(device, first_tile + (at + 2).min(count - 1), &mut first);
        store(device, &kept, first_tile + at);
        process(device, &second, &mut held);
        land(device, first_tile + (at + 3).min(count - 1), &mut second);
        store(device, &held, first_tile + at + 1);
    }
    if count % 2 == 1 {
        process(device, &first, &mut kept);
        store(device, &kept, first_tile + count - 1);
    }
    interval
}

/// Fuses Q/K head normalization, rotary embedding, and direct DM-to-Tokens K packing over every
/// strip fully contained in a [`PackPlan`] run; boundary strips fall back to `boundary_key`.
#[allow(clippy::type_complexity)]
pub(crate) fn norm_and_rotate_and_pack_live<
    Width: AxisName,
    R: AxisName,
    S: AxisName,
    Chips: M,
    const N: usize,
>(
    device: &mut Device,
    input: Live<
        (
            &HbmTensor<bf16, Chips, m![R, Width]>,
            &HbmTensor<bf16, Chips, m![R, Width]>,
        ),
        R,
    >,
    norms: (
        &tiles::Normalize<Width, crate::ops::attention::flash::Head, Chips>,
        &tiles::Normalize<Width, crate::ops::attention::flash::Head, Chips>,
    ),
    rotation: &Rotation<crate::ops::attention::flash::Head, Chips, R>,
    plan: &crate::ops::attention::full::PackPlan<R, S, N>,
    output: (
        &mut HbmTensor<bf16, Chips, m![R, Width]>,
        &mut HbmTensor<bf16, Chips, m![R, Width]>,
        &mut crate::ops::attention::flash::Tokens<
            S,
            crate::ops::attention::flash::HeadPairs<Width>,
            Chips,
        >,
    ),
) -> Live<(), R> {
    use crate::ops::attention::flash::Head;
    use crate::ops::attention::full::PackKeys;
    use tiles::Pass as _;
    type Tile<W, H, C> = tiles::Tile<bf16, W, H, C, tiles::Rows<W, H>>;
    type HeadTile<W, H, C> = tiles::Tile<bf16, W, H, C, tiles::Columns<W, H>>;
    type Landing<W, H, C> = (
        (Tile<W, H, C>, Tile<W, H, C>),
        (LandedTable<W, H, C>, LandedTable<W, H, C>),
    );
    const {
        assert!(tiles::Strip::<Width, Head>::SIZE > 0);
    }
    let strip_size = tiles::Strip::<Width, Head>::SIZE;
    let interval = input.with(());
    let (first_tile, count) = interval.groups::<tiles::Strip<Width, Head>>();
    if count == 0 {
        return interval;
    }
    let (query, key) = *input.value();
    let (rotated_query, boundary_key, packed_keys) = output;
    let pack = PackKeys::<S>::default();
    pack.clear_trailing(device, plan, packed_keys);

    let table = |device: &mut Device,
                 coefficients: &CoefficientRows<R, Head, Chips>,
                 at: usize,
                 landed: &mut LandedTable<Width, Head, Chips>| {
        // SAFETY: the checked interval stays in R; each tile is one complete row group.
        unsafe {
            coefficients.view().reshape::<Chips, m![
                { tiles::S<R, Width, Head> },
                { tiles::T<Width, Head> },
                OutputHalf,
                { Symbol<Row<Head>> }
            ]>()
        }
        .tile::<m![{ tiles::S<R, Width, Head> }], 1, m![
            { tiles::S<R, Width, Head> } = 1 # ({ tiles::S<R, Width, Head> }),
            { tiles::T<Width, Head> },
            OutputHalf,
            { Symbol<Row<Head>> }
        ]>(at)
        .to_dm_view(&mut device.tdma, landed.view_mut());
    };
    let land = |device: &mut Device, at: usize, landing: &mut Landing<Width, Head, Chips>| {
        tiles::Layout::<R, Width, Head, Chips>::to_dm(query, device, at, &mut landing.0.0);
        tiles::Layout::<R, Width, Head, Chips>::to_dm(key, device, at, &mut landing.0.1);
        table(device, &rotation.low, at, &mut landing.1.0);
        table(device, &rotation.high, at, &mut landing.1.1);
    };
    let operand = |device: &mut Device,
                   landed: &LandedTable<Width, Head, Chips>|
     -> TileCoefficients<Width, Head, Chips> {
        device
            .sub
            .begin(landed.view())
            .fetch::<m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 16], m![{ Symbol<Row<Head>> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 8], m![{ Symbol<Row<Head>> } % 8]>()
            .to_vrf()
    };
    let mut norm_q: Tile<Width, Head, Chips> = DmTensor::new();
    let mut norm_k: Tile<Width, Head, Chips> = DmTensor::new();
    let mut first: Landing<Width, Head, Chips> = (
        (DmTensor::new(), DmTensor::new()),
        (DmTensor::new(), DmTensor::new()),
    );
    let mut bnd_out: (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>) =
        (DmTensor::new(), DmTensor::new());

    let placements = plan.placements();
    let end_tile = first_tile + count;
    let bounds = |idx: usize| {
        let (s, _, r) = placements[idx];
        let start = s.min(R::SIZE);
        let end = (start + r).min(R::SIZE);
        let a = start.div_ceil(strip_size).max(first_tile).min(end_tile);
        let b = (end / strip_size).min(end_tile).max(a);
        (a, b)
    };
    let (a0, b0) = if const { N > 0 } {
        bounds(0)
    } else {
        (first_tile, first_tile)
    };
    let (a1, b1) = if const { N > 1 } { bounds(1) } else { (b0, b0) };
    let (a2, b2) = if const { N > 2 } { bounds(2) } else { (b1, b1) };
    let (a3, b3) = if const { N > 3 } { bounds(3) } else { (b2, b2) };
    if const {
        R::SIZE >= 1024
            && tiles::Strip::<Width, Head>::SIZE == 256
            && S::SIZE * crate::ops::attention::flash::Span::SIZE >= 1024
    } {
        type MacroRows<W, H> = m![MacroSub, { tiles::Rows<W, H> }];
        type MacroCols<W, H> = m![
            { crate::ops::attention::full::heads::H<W, H> } % ({ tiles::K<W, H> }),
            MacroSub,
            { tiles::T<W, H> } % ({ tiles::D<W, H> })
        ];
        type MacroTile<W, H, C> = tiles::Tile<bf16, W, H, C, MacroRows<W, H>>;
        type MacroHeadTile<W, H, C> = tiles::Tile<bf16, W, H, C, MacroCols<W, H>>;
        type MacroTable<W, H, C> = DmTensor<
            bf16,
            C,
            tiles::Half<W, H>,
            tiles::Slices<W, H>,
            m![MacroSub, { Lines<W, H> }, OutputHalf, { Symbol<Row<Head>> }],
        >;
        type MacroLanding<W, H, C> = (
            (MacroTile<W, H, C>, MacroTile<W, H, C>),
            (MacroTable<W, H, C>, MacroTable<W, H, C>),
        );

        let load_macro_rows = |device: &mut Device,
                               src: &HbmTensor<bf16, Chips, m![R, Width]>,
                               row_at: usize,
                               dst: &mut MacroTile<Width, Head, Chips>| {
            let row = row_at.min(R::SIZE - 1024);
            // SAFETY: `Width` splits into `(H, Head)` and tiling `R` by 1024 preserves coordinates.
            let view = unsafe {
                src.view().reshape::<Chips, m![
                    R,
                    { crate::ops::attention::full::heads::H<Width, Head> },
                    Head
                ]>()
            }
            .tile::<m![R], 1024, m![
                R = Macro1024 # R,
                { crate::ops::attention::full::heads::H<Width, Head> },
                Head
            ]>(row);
            // SAFETY: renaming the tiled 1024-row axis to `Macro1024` preserves every coordinate.
            let view = unsafe {
                view.reshape::<Chips, m![
                    Macro1024 # R,
                    { crate::ops::attention::full::heads::H<Width, Head> },
                    Head
                ]>()
            };
            // SAFETY: `2 * 32 * 4 * 4 == 1024` preserves monotonic row order into `Macro1024`.
            let dst_view = unsafe {
                dst.view_mut().reshape::<
                    Chips,
                    m![Macro1024 / 512],
                    m![
                        { crate::ops::attention::full::heads::H<Width, Head> } / ({ tiles::K<Width, Head> }) # ({ tiles::P<Width, Head> }),
                        Macro1024 % 512 / 16
                    ],
                    m![
                        Macro1024 % 16,
                        { crate::ops::attention::full::heads::H<Width, Head> } % ({ tiles::K<Width, Head> }),
                        Head
                    ],
                >()
            };
            view.to_dm_view(&mut device.tdma, dst_view);
        };
        let store_macro_rows = |device: &mut Device,
                                dst: &mut HbmTensor<bf16, Chips, m![R, Width]>,
                                tile: &MacroTile<Width, Head, Chips>,
                                row_at: usize| {
            let row = row_at.min(R::SIZE - 1024);
            // SAFETY: `Width` splits into `(H, Head)` and tiling `R` by 1024 preserves coordinates.
            let view = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    R,
                    { crate::ops::attention::full::heads::H<Width, Head> },
                    Head
                ]>()
            }
            .tile::<m![R], 1024, m![
                R = Macro1024 #{!} R,
                { crate::ops::attention::full::heads::H<Width, Head> },
                Head
            ]>(row);
            // SAFETY: renaming the tiled 1024-row axis to `Macro1024` preserves every coordinate.
            let view = unsafe {
                view.reshape::<Chips, m![
                    Macro1024 #{!} R,
                    { crate::ops::attention::full::heads::H<Width, Head> },
                    Head
                ]>()
            };
            // SAFETY: `2 * 32 * 4 * 4 == 1024` preserves monotonic row order into `Macro1024`.
            let src_view = unsafe {
                tile.view().reshape::<
                    Chips,
                    m![Macro1024 / 512],
                    m![
                        { crate::ops::attention::full::heads::H<Width, Head> } / ({ tiles::K<Width, Head> }) # ({ tiles::P<Width, Head> }),
                        Macro1024 % 512 / 16
                    ],
                    m![
                        Macro1024 % 16,
                        { crate::ops::attention::full::heads::H<Width, Head> } % ({ tiles::K<Width, Head> }),
                        Head
                    ],
                >()
            };
            src_view.to_hbm_view(&mut device.tdma, view);
        };
        let load_macro_table = |device: &mut Device,
                                coefficients: &CoefficientRows<R, Head, Chips>,
                                row_at: usize,
                                landed: &mut MacroTable<Width, Head, Chips>| {
            let row = row_at.min(R::SIZE - 1024);
            let view = coefficients.view().tile::<m![R], 1024, m![
                R = Macro1024 # R,
                Head
            ]>(row);
            // SAFETY: renaming the tiled 1024-row axis and splitting `Head` preserves every coordinate.
            let view = unsafe {
                view.reshape::<Chips, m![
                    Macro1024 # R,
                    OutputHalf,
                    { Symbol<Row<Head>> }
                ]>()
            };
            // SAFETY: `2 * 32 * 4 * 4 == 1024` preserves monotonic row order into `Macro1024`.
            let dst_view = unsafe {
                landed.view_mut().reshape::<
                    Chips,
                    m![Macro1024 / 512],
                    m![
                        { crate::ops::attention::full::heads::H<Width, Head> } / ({ tiles::K<Width, Head> }) # ({ tiles::P<Width, Head> }),
                        Macro1024 % 512 / 16
                    ],
                    m![Macro1024 % 16, OutputHalf, { Symbol<Row<Head>> }],
                >()
            };
            view.to_dm_view(&mut device.tdma, dst_view);
        };
        let land_macro = |device: &mut Device,
                          row_at: usize,
                          landing: &mut MacroLanding<Width, Head, Chips>| {
            load_macro_rows(device, query, row_at, &mut landing.0.0);
            load_macro_rows(device, key, row_at, &mut landing.0.1);
            load_macro_table(device, &rotation.low, row_at, &mut landing.1.0);
            load_macro_table(device, &rotation.high, row_at, &mut landing.1.1);
        };
        let operand_sub = |device: &mut Device,
                           landed: &MacroTable<Width, Head, Chips>,
                           sub: usize|
         -> TileCoefficients<Width, Head, Chips> {
            let slice = landed
                .view()
                .tile::<m![MacroSub], 1, m![
                    MacroSub = 1 # MacroSub,
                    { Lines<Width, Head> },
                    OutputHalf,
                    { Symbol<Row<Head>> }
                ]>(sub);
            device
                .sub
                .begin(slice)
                .fetch::<m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 16], m![{ Symbol<Row<Head>> } % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 8], m![{ Symbol<Row<Head>> } % 8]>()
                .to_vrf()
        };

        let mut m_norm_q: MacroTile<Width, Head, Chips> = DmTensor::new();
        let mut m_norm_k: MacroTile<Width, Head, Chips> = DmTensor::new();
        let mut m_first: MacroLanding<Width, Head, Chips> = (
            (DmTensor::new(), DmTensor::new()),
            (DmTensor::new(), DmTensor::new()),
        );
        let mut m_second: MacroLanding<Width, Head, Chips> = (
            (DmTensor::new(), DmTensor::new()),
            (DmTensor::new(), DmTensor::new()),
        );
        let mut m_kept: (MacroTile<Width, Head, Chips>, MacroHeadTile<Width, Head, Chips>) =
            (DmTensor::new(), DmTensor::new());
        let mut m_held: (MacroTile<Width, Head, Chips>, MacroHeadTile<Width, Head, Chips>) =
            (DmTensor::new(), DmTensor::new());
        let mut rem_out: (Tile<Width, Head, Chips>, HeadTile<Width, Head, Chips>) =
            (DmTensor::new(), DmTensor::new());

        let mut process_macro =
            |device: &mut Device,
             landing: &MacroLanding<Width, Head, Chips>,
             outputs: &mut (MacroTile<Width, Head, Chips>, MacroHeadTile<Width, Head, Chips>)| {
                norms.0.apply(device, &landing.0.0, 0, &mut m_norm_q);
                norms.1.apply(device, &landing.0.1, 0, &mut m_norm_k);
                for sub in 0..4 {
                    let coefficients = (
                        operand_sub(device, &landing.1.0, sub),
                        operand_sub(device, &landing.1.1, sub),
                    );
                    let q_in = m_norm_q.view().tile::<m![MacroSub], 1, m![
                        MacroSub = 1 # MacroSub,
                        { tiles::Rows<Width, Head> },
                        Head
                    ]>(sub);
                    let q_out = outputs.0.view_mut().tile::<m![MacroSub], 1, m![
                        MacroSub = 1 #{!} MacroSub,
                        { tiles::Rows<Width, Head> },
                        Head
                    ]>(sub);
                    rotate_tile_view::<
                        Head,
                        Chips,
                        Width,
                        m![MacroSub = 1 # MacroSub, { tiles::Rows<Width, Head> }],
                        tiles::Rows<Width, Head>,
                        m![MacroSub = 1 #{!} MacroSub, { tiles::Rows<Width, Head> }],
                        _,
                        _,
                    >(device, q_in, &coefficients, q_out);
                    let k_in = m_norm_k.view().tile::<m![MacroSub], 1, m![
                        MacroSub = 1 # MacroSub,
                        { tiles::Rows<Width, Head> },
                        Head
                    ]>(sub);
                    let k_out = outputs.1.view_mut().tile::<m![MacroSub], 1, m![
                        { crate::ops::attention::full::heads::H<Width, Head> } % ({ tiles::K<Width, Head> }),
                        MacroSub = 1 #{!} MacroSub,
                        { tiles::T<Width, Head> } % ({ tiles::D<Width, Head> }),
                        Head
                    ]>(sub);
                    rotate_tile_view::<
                        Head,
                        Chips,
                        Width,
                        m![MacroSub = 1 # MacroSub, { tiles::Rows<Width, Head> }],
                        tiles::Columns<Width, Head>,
                        m![
                            { crate::ops::attention::full::heads::H<Width, Head> } % ({ tiles::K<Width, Head> }),
                            MacroSub = 1 #{!} MacroSub,
                            { tiles::T<Width, Head> } % ({ tiles::D<Width, Head> })
                        ],
                        _,
                        _,
                    >(device, k_in, &coefficients, k_out);
                }
            };
        let mut direct_run_macro =
            |device: &mut Device,
             (src, dst, _rows): (usize, usize, usize),
             a_strip: usize,
             b_strip: usize,
             rotated_query: &mut HbmTensor<bf16, Chips, m![R, Width]>,
             packed_keys: &mut crate::ops::attention::flash::Tokens<
                S,
                crate::ops::attention::flash::HeadPairs<Width>,
                Chips,
            >| {
                if b_strip > a_strip {
                    let start = src.min(R::SIZE);
                    let run_count = b_strip - a_strip;
                    let dest_base = dst + a_strip * strip_size - start;
                    let macros = run_count / 4;
                    let rem = run_count % 4;
                    if macros > 0 {
                        let base_row = a_strip * strip_size;
                        land_macro(device, base_row, &mut m_first);
                        if macros > 1 {
                            land_macro(device, base_row + 1024, &mut m_second);
                        }
                        for pair in 0..macros / 2 {
                            let at = 2 * pair;
                            process_macro(device, &m_first, &mut m_kept);
                            land_macro(
                                device,
                                base_row + (at + 2).min(macros - 1) * 1024,
                                &mut m_first,
                            );
                            store_macro_rows(
                                device,
                                rotated_query,
                                &m_kept.0,
                                base_row + at * 1024,
                            );
                                pack.store_dm_macro::<Width, Chips, MacroSub>(
                                    device,
                                    &m_kept.1,
                                    packed_keys,
                                    dest_base + at * 1024,
                                );
                                process_macro(device, &m_second, &mut m_held);
                                land_macro(
                                    device,
                                    base_row + (at + 3).min(macros - 1) * 1024,
                                    &mut m_second,
                                );
                                store_macro_rows(
                                    device,
                                    rotated_query,
                                    &m_held.0,
                                    base_row + (at + 1) * 1024,
                                );
                                pack.store_dm_macro::<Width, Chips, MacroSub>(
                                    device,
                                    &m_held.1,
                                    packed_keys,
                                    dest_base + (at + 1) * 1024,
                                );
                            }
                            if macros % 2 == 1 {
                                let last = macros - 1;
                                process_macro(device, &m_first, &mut m_kept);
                                store_macro_rows(
                                    device,
                                    rotated_query,
                                    &m_kept.0,
                                    base_row + last * 1024,
                                );
                                pack.store_dm_macro::<Width, Chips, MacroSub>(
                                    device,
                                    &m_kept.1,
                                    packed_keys,
                                    dest_base + last * 1024,
                                );
                            }
                        }
                        for r in 0..rem {
                            let strip = a_strip + macros * 4 + r;
                            land(device, strip, &mut first);
                            norms.0.apply(device, &first.0.0, 0, &mut norm_q);
                            norms.1.apply(device, &first.0.1, 0, &mut norm_k);
                        let coefficients =
                            (operand(device, &first.1.0), operand(device, &first.1.1));
                        RotateTile::<Head>(core::marker::PhantomData)
                            .forward(device, (&norm_q, &coefficients, &mut rem_out.0));
                        RotateTile::<Head>(core::marker::PhantomData)
                            .forward(device, (&norm_k, &coefficients, &mut rem_out.1));
                        tiles::Layout::<R, Width, Head, Chips>::store(
                            rotated_query,
                            device,
                            &rem_out.0,
                            strip,
                        );
                        pack.store_dm_strip(
                            device,
                            &rem_out.1,
                            packed_keys,
                            dest_base + (macros * 4 + r) * strip_size,
                        );
                    }
                }
            };
        if const { N > 0 } {
            direct_run_macro(device, placements[0], a0, b0, rotated_query, packed_keys);
        }
        if const { N > 1 } {
            direct_run_macro(device, placements[1], a1, b1, rotated_query, packed_keys);
        }
        if const { N > 2 } {
            direct_run_macro(device, placements[2], a2, b2, rotated_query, packed_keys);
        }
        if const { N > 3 } {
            direct_run_macro(device, placements[3], a3, b3, rotated_query, packed_keys);
        }
    } else {
        let mut second: Landing<Width, Head, Chips> = (
            (DmTensor::new(), DmTensor::new()),
            (DmTensor::new(), DmTensor::new()),
        );
        let mut kept: (Tile<Width, Head, Chips>, HeadTile<Width, Head, Chips>) =
            (DmTensor::new(), DmTensor::new());
        let mut held: (Tile<Width, Head, Chips>, HeadTile<Width, Head, Chips>) =
            (DmTensor::new(), DmTensor::new());
        let mut process_direct =
            |device: &mut Device,
             landing: &Landing<Width, Head, Chips>,
             outputs: &mut (Tile<Width, Head, Chips>, HeadTile<Width, Head, Chips>)| {
                norms.0.apply(device, &landing.0.0, 0, &mut norm_q);
                norms.1.apply(device, &landing.0.1, 0, &mut norm_k);
                let coefficients = (operand(device, &landing.1.0), operand(device, &landing.1.1));
                RotateTile::<Head>(core::marker::PhantomData)
                    .forward(device, (&norm_q, &coefficients, &mut outputs.0));
                RotateTile::<Head>(core::marker::PhantomData)
                    .forward(device, (&norm_k, &coefficients, &mut outputs.1));
            };
        let mut direct_run = |device: &mut Device,
                              (src, dst, _rows): (usize, usize, usize),
                              a_strip: usize,
                              b_strip: usize,
                              rotated_query: &mut HbmTensor<bf16, Chips, m![R, Width]>,
                              packed_keys: &mut crate::ops::attention::flash::Tokens<
            S,
            crate::ops::attention::flash::HeadPairs<Width>,
            Chips,
        >| {
            if b_strip > a_strip {
                let start = src.min(R::SIZE);
                let run_count = b_strip - a_strip;
                let dest_base = dst + a_strip * strip_size - start;
                land(device, a_strip, &mut first);
                if run_count > 1 {
                    land(device, a_strip + 1, &mut second);
                }
                for pair in 0..run_count / 2 {
                    let at = 2 * pair;
                    process_direct(device, &first, &mut kept);
                    land(device, a_strip + (at + 2).min(run_count - 1), &mut first);
                    tiles::Layout::<R, Width, Head, Chips>::store(
                        rotated_query,
                        device,
                        &kept.0,
                        a_strip + at,
                    );
                    pack.store_dm_strip(device, &kept.1, packed_keys, dest_base + at * strip_size);
                    process_direct(device, &second, &mut held);
                    land(device, a_strip + (at + 3).min(run_count - 1), &mut second);
                    tiles::Layout::<R, Width, Head, Chips>::store(
                        rotated_query,
                        device,
                        &held.0,
                        a_strip + at + 1,
                    );
                    pack.store_dm_strip(
                        device,
                        &held.1,
                        packed_keys,
                        dest_base + (at + 1) * strip_size,
                    );
                }
                if run_count % 2 == 1 {
                    let last = a_strip + run_count - 1;
                    process_direct(device, &first, &mut kept);
                    tiles::Layout::<R, Width, Head, Chips>::store(
                        rotated_query,
                        device,
                        &kept.0,
                        last,
                    );
                    pack.store_dm_strip(
                        device,
                        &kept.1,
                        packed_keys,
                        dest_base + (run_count - 1) * strip_size,
                    );
                }
            }
        };
        if const { N > 0 } {
            direct_run(device, placements[0], a0, b0, rotated_query, packed_keys);
        }
        if const { N > 1 } {
            direct_run(device, placements[1], a1, b1, rotated_query, packed_keys);
        }
        if const { N > 2 } {
            direct_run(device, placements[2], a2, b2, rotated_query, packed_keys);
        }
        if const { N > 3 } {
            direct_run(device, placements[3], a3, b3, rotated_query, packed_keys);
        }
    }
    let mut process_boundary =
        |device: &mut Device,
         landing: &Landing<Width, Head, Chips>,
         outputs: &mut (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>)| {
            norms.0.apply(device, &landing.0.0, 0, &mut norm_q);
            norms.1.apply(device, &landing.0.1, 0, &mut norm_k);
            let coefficients = (operand(device, &landing.1.0), operand(device, &landing.1.1));
            RotateTile::<Head>(core::marker::PhantomData)
                .forward(device, (&norm_q, &coefficients, &mut outputs.0));
            RotateTile::<Head>(core::marker::PhantomData)
                .forward(device, (&norm_k, &coefficients, &mut outputs.1));
        };
    let mut gap = |device: &mut Device,
                   lo: usize,
                   hi: usize,
                   rotated_query: &mut HbmTensor<bf16, Chips, m![R, Width]>,
                   boundary_key: &mut HbmTensor<bf16, Chips, m![R, Width]>| {
        for offset in 0..hi - lo {
            let strip = lo + offset;
            land(device, strip, &mut first);
            process_boundary(device, &first, &mut bnd_out);
            tiles::Layout::<R, Width, Head, Chips>::store(rotated_query, device, &bnd_out.0, strip);
            tiles::Layout::<R, Width, Head, Chips>::store(boundary_key, device, &bnd_out.1, strip);
        }
    };
    gap(device, first_tile, a0, rotated_query, boundary_key);
    gap(device, b0, a1, rotated_query, boundary_key);
    gap(device, b1, a2, rotated_query, boundary_key);
    gap(device, b2, a3, rotated_query, boundary_key);
    gap(device, b3, end_tile, rotated_query, boundary_key);
    pack.write_boundaries::<R, Width, Chips, N>(
        device,
        interval.with(&*boundary_key),
        plan,
        strip_size,
        packed_keys,
    );
    interval
}
