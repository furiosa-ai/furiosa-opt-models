//! Prefetch rotary coefficient rows alongside the Q/K tiles that consume them.

use furiosa_opt_std::prelude::*;

use super::{
    CoefficientRows, Lines, OutputHalf, PackedRotaryOut, RotateTile, Rotation, Row, RowPair,
    TileCoefficients, rotate_tile_view, tiles,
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

type StripNormPair<'a, Width, Chips> = (
    &'a tiles::Normalize<Width, crate::ops::attention::flash::Head, Chips>,
    &'a tiles::Normalize<Width, crate::ops::attention::flash::Head, Chips>,
);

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

/// Fuse Q/K head normalization, rotary embedding, and direct DM-to-Tokens K packing over every
/// strip fully contained in a [`PackPlan`] run; boundary strips fall back to `boundary_key`.
pub(crate) fn pack_rotated<
    Width: AxisName,
    R: AxisName,
    S: AxisName,
    Chips: M,
    const N: usize,
    const MIN_KEYS: usize,
    const SCRATCH: usize,
>(
    device: &mut Device,
    input: Live<RowPair<'_, R, Width, Chips>, R>,
    norms: StripNormPair<'_, Width, Chips>,
    rotation: &Rotation<crate::ops::attention::flash::Head, Chips, R>,
    inputs: &crate::ops::attention::full::PackInputs<R, S, Chips, N, MIN_KEYS, SCRATCH>,
    output: PackedRotaryOut<'_, R, Width, S, Chips>,
) -> Live<(), R> {
    use crate::ops::attention::flash::Head;
    use crate::ops::attention::full::{DirectRun, PackKeys};
    use tiles::Pass as _;
    type Tile<W, H, C> = tiles::Tile<bf16, W, H, C, tiles::Rows<W, H>>;
    type HeadTile<W, H, C> = tiles::Tile<bf16, W, H, C, tiles::Columns<W, H>>;
    type Landing<W, H, C> = (
        (Tile<W, H, C>, Tile<W, H, C>),
        (LandedTable<W, H, C>, LandedTable<W, H, C>),
    );
    let strip_size = tiles::Strip::<Width, Head>::SIZE;
    let interval = input.with(());
    let (first_tile, count) = interval.groups::<tiles::Strip<Width, Head>>();
    let (rotated_query, boundary_key, packed_keys) = output;
    let pack = PackKeys::<S>::default();
    if count == 0 {
        pack.clear_trailing(device, inputs.read_key_count(), packed_keys);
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
    let mut first: Landing<Width, Head, Chips> = (
        (DmTensor::new(), DmTensor::new()),
        (DmTensor::new(), DmTensor::new()),
    );
    let mut bnd_out: (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>) =
        (DmTensor::new(), DmTensor::new());

    if const { tiles::Strip::<Width, Head>::SIZE != 256 } {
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
        for offset in 0..count {
            let strip = first_tile + offset;
            land(device, strip, &mut first);
            process_boundary(device, &first, &mut bnd_out);
            tiles::Layout::<R, Width, Head, Chips>::store(rotated_query, device, &bnd_out.0, strip);
            tiles::Layout::<R, Width, Head, Chips>::store(boundary_key, device, &bnd_out.1, strip);
        }
        pack.write_from_inputs(device, interval.with(&*boundary_key), inputs, packed_keys);
        return interval;
    }

    pack.clear_trailing(device, inputs.read_key_count(), packed_keys);
    let direct = inputs.read_direct();
    let [r0, r1, r2, r3] = direct.runs();
    if const { R::SIZE >= 1024 && S::SIZE * crate::ops::attention::flash::Span::SIZE >= 1024 } {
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

        let load_macro_rows =
            |device: &mut Device,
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
        let load_macro_table =
            |device: &mut Device,
             coefficients: &CoefficientRows<R, Head, Chips>,
             row_at: usize,
             landed: &mut MacroTable<Width, Head, Chips>| {
                let row = row_at.min(R::SIZE - 1024);
                let view = coefficients
                    .view()
                    .tile::<m![R], 1024, m![R = Macro1024 # R, Head]>(row);
                // SAFETY: renaming the tiled 1024-row axis and splitting `Head` preserves every coordinate.
                let view = unsafe {
                    view.reshape::<Chips, m![Macro1024 # R, OutputHalf, { Symbol<Row<Head>> }]>()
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
        let land_macro =
            |device: &mut Device, row_at: usize, landing: &mut MacroLanding<Width, Head, Chips>| {
                load_macro_rows(device, query, row_at, &mut landing.0.0);
                load_macro_rows(device, key, row_at, &mut landing.0.1);
                load_macro_table(device, &rotation.low, row_at, &mut landing.1.0);
                load_macro_table(device, &rotation.high, row_at, &mut landing.1.1);
            };
        let operand_sub = |device: &mut Device,
                           landed: &MacroTable<Width, Head, Chips>,
                           sub: usize|
         -> TileCoefficients<Width, Head, Chips> {
            let slice = landed.view().tile::<m![MacroSub], 1, m![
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
        let mut m_kept: (
            MacroTile<Width, Head, Chips>,
            MacroHeadTile<Width, Head, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let mut m_held: (
            MacroTile<Width, Head, Chips>,
            MacroHeadTile<Width, Head, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let mut rem_out: (Tile<Width, Head, Chips>, HeadTile<Width, Head, Chips>) =
            (DmTensor::new(), DmTensor::new());

        let mut process_macro = |device: &mut Device,
                                 landing: &MacroLanding<Width, Head, Chips>,
                                 outputs: &mut (
            MacroTile<Width, Head, Chips>,
            MacroHeadTile<Width, Head, Chips>,
        )| {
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
        let mut direct_run_macro = |device: &mut Device,
                                    run: DirectRun,
                                    rotated_query: &mut HbmTensor<bf16, Chips, m![R, Width]>,
                                    packed_keys: &mut crate::ops::attention::flash::Tokens<
            S,
            crate::ops::attention::flash::HeadPairs<Width>,
            Chips,
        >| {
            if run.end > run.start {
                let run_count = run.end - run.start;
                let dest_base = run.dest;
                let macros = run_count / 4;
                let rem = run_count % 4;
                if macros > 0 {
                    let base_row = run.start * strip_size;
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
                        store_macro_rows(device, rotated_query, &m_kept.0, base_row + at * 1024);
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
                        store_macro_rows(device, rotated_query, &m_kept.0, base_row + last * 1024);
                        pack.store_dm_macro::<Width, Chips, MacroSub>(
                            device,
                            &m_kept.1,
                            packed_keys,
                            dest_base + last * 1024,
                        );
                    }
                }
                for r in 0..rem {
                    let strip = run.start + macros * 4 + r;
                    land(device, strip, &mut first);
                    norms.0.apply(device, &first.0.0, 0, &mut norm_q);
                    norms.1.apply(device, &first.0.1, 0, &mut norm_k);
                    let coefficients = (operand(device, &first.1.0), operand(device, &first.1.1));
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
        direct_run_macro(device, r0, rotated_query, packed_keys);
        direct_run_macro(device, r1, rotated_query, packed_keys);
        direct_run_macro(device, r2, rotated_query, packed_keys);
        direct_run_macro(device, r3, rotated_query, packed_keys);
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
                              run: DirectRun,
                              rotated_query: &mut HbmTensor<bf16, Chips, m![R, Width]>,
                              packed_keys: &mut crate::ops::attention::flash::Tokens<
            S,
            crate::ops::attention::flash::HeadPairs<Width>,
            Chips,
        >| {
            if run.end > run.start {
                let run_count = run.end - run.start;
                let dest_base = run.dest;
                land(device, run.start, &mut first);
                if run_count > 1 {
                    land(device, run.start + 1, &mut second);
                }
                for pair in 0..run_count / 2 {
                    let at = 2 * pair;
                    process_direct(device, &first, &mut kept);
                    land(device, run.start + (at + 2).min(run_count - 1), &mut first);
                    tiles::Layout::<R, Width, Head, Chips>::store(
                        rotated_query,
                        device,
                        &kept.0,
                        run.start + at,
                    );
                    pack.store_dm_strip(device, &kept.1, packed_keys, dest_base + at * strip_size);
                    process_direct(device, &second, &mut held);
                    land(device, run.start + (at + 3).min(run_count - 1), &mut second);
                    tiles::Layout::<R, Width, Head, Chips>::store(
                        rotated_query,
                        device,
                        &held.0,
                        run.start + at + 1,
                    );
                    pack.store_dm_strip(
                        device,
                        &held.1,
                        packed_keys,
                        dest_base + (at + 1) * strip_size,
                    );
                }
                if run_count % 2 == 1 {
                    let last = run.start + run_count - 1;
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
        direct_run(device, r0, rotated_query, packed_keys);
        direct_run(device, r1, rotated_query, packed_keys);
        direct_run(device, r2, rotated_query, packed_keys);
        direct_run(device, r3, rotated_query, packed_keys);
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
    for offset in 0..count {
        let strip = first_tile + offset;
        let direct_covered = (r0.start..r0.end).contains(&strip)
            || (r1.start..r1.end).contains(&strip)
            || (r2.start..r2.end).contains(&strip)
            || (r3.start..r3.end).contains(&strip);
        if !direct_covered {
            land(device, strip, &mut first);
            process_boundary(device, &first, &mut bnd_out);
            tiles::Layout::<R, Width, Head, Chips>::store(rotated_query, device, &bnd_out.0, strip);
            tiles::Layout::<R, Width, Head, Chips>::store(boundary_key, device, &bnd_out.1, strip);
        }
    }
    pack.write_boundaries(device, interval.with(&*boundary_key), inputs, packed_keys);
    interval
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::attention::flash::{Duo, Head, HeadPairs, Span, Tokens};
    use crate::ops::attention::full::{HeadNorm, PackInputs, PackPlan, StageNorm};
    use crate::ops::rotary::{PackRotated, Rotary};
    use crate::tensor::axis::Rows;
    use crate::tensor::parallel::Chip;
    use core::marker::PhantomData;
    use furiosa_opt_std::runtime::launch;

    axes![Two = 2, Width = 1792];
    type Cap = Rows<2048>;
    type Norm = HeadNorm<
        Head,
        Chip,
        HbmTensor<f32, Chip, m![Head]>,
        HbmTensor<f32, Chip, m![1]>,
        EPS,
        Head,
    >;
    type PlanInput = PackInputs<Cap, Two, Chip, 4>;
    const EPS: usize = (1e-5f32).to_bits() as usize;

    #[device(chip = 1)]
    fn run_pack_rotated(
        device: &mut Device,
        norms: (&Norm, &Norm),
        rows: (
            &HbmTensor<bf16, Chip, m![Cap, Width]>,
            &HbmTensor<bf16, Chip, m![Cap, Width]>,
        ),
        rotation: &Rotation<Head, Chip, Cap>,
        plan: &PlanInput,
    ) -> (
        HbmTensor<bf16, Chip, m![Cap, Width]>,
        Tokens<Two, HeadPairs<Width>, Chip>,
    ) {
        let interval = plan.read().source_work();
        let mut rotated_q = HbmTensor::new();
        let mut boundary_k = HbmTensor::new();
        let mut packed_k = HbmTensor::new();
        let q_norm = norms.0.forward(&mut *device, StageNorm::new());
        let k_norm = norms.1.forward(&mut *device, StageNorm::new());
        Rotary::<Head, Head, bf16, Chip>::new().forward(
            device,
            PackRotated {
                rows: interval.with(rows),
                norms: (&q_norm, &k_norm),
                rotation,
                inputs: plan,
                output: (&mut rotated_q, &mut boundary_k, &mut packed_k),
            },
        );
        (rotated_q, packed_k)
    }

    /// PackRotated fuses head normalization, rotary embedding, and Macro1024/boundary key packing
    /// to match the scalar FP64 reference.
    #[tokio::test(flavor = "current_thread")]
    async fn pack_rotated_macro1024_and_boundaries_match_fp64() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let heads = Width::SIZE / Head::SIZE;
        let eps = f32::from_bits(EPS as u32);
        let gain = |kind: usize, d: usize| 1.0 + ((d * 7 + kind * 5) % 19) as f32 / 32.0;
        let raw = |kind: usize, row: usize, col: usize| {
            bf16::from_f32((((row * 5 + col * 3 + kind * 11) % 31) as f32 - 15.0) / 16.0)
        };
        let mut make_norm = async |kind: usize| Norm {
            weight: HostTensor::<f32, m![Head]>::from_vec((0..Head::SIZE).map(|d| gain(kind, d)))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            epsilon: HostTensor::<f32, m![1]>::from_vec([eps])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            head: PhantomData,
        };
        let q_norm = make_norm(0).await;
        let k_norm = make_norm(1).await;
        let raw_q = HostTensor::<bf16, m![Cap, Width]>::from_vec(
            (0..Cap::SIZE * Width::SIZE).map(|at| raw(0, at / Width::SIZE, at % Width::SIZE)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let raw_k = HostTensor::<bf16, m![Cap, Width]>::from_vec(
            (0..Cap::SIZE * Width::SIZE).map(|at| raw(1, at / Width::SIZE, at % Width::SIZE)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let mut low = vec![bf16::from_f32(0.0); Cap::SIZE * Head::SIZE];
        let mut high = low.clone();
        for row in 0..Cap::SIZE {
            for angle in 0..64 {
                let phase = ((row % 37) as f32 * 0.125) / (1.0 + (angle % 16) as f32);
                let (c, s) = (bf16::from_f32(phase.cos()), bf16::from_f32(phase.sin()));
                low[row * Head::SIZE + angle] = c;
                low[row * Head::SIZE + 64 + angle] = s;
                high[row * Head::SIZE + angle] = bf16::from_bits(s.to_bits() ^ 0x8000);
                high[row * Head::SIZE + 64 + angle] = c;
            }
        }
        let rotation = Rotation {
            low: HostTensor::<bf16, m![Cap, Head]>::from_vec(low.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            high: HostTensor::<bf16, m![Cap, Head]>::from_vec(high.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        };
        let runs = [(17..1600, 0..1583), (1700..2020, 1583..1903)];
        let plan = PackPlan::<Cap, Two, 4>::try_from_runs(0..Cap::SIZE, runs).unwrap();
        let request = PlanInput::upload(&mut device, &plan).await.unwrap();
        let (got_q, got_k) = launch(
            run_pack_rotated,
            (
                &mut device,
                (&q_norm, &k_norm),
                (&raw_q, &raw_k),
                &rotation,
                &request,
            ),
        )
        .await
        .unwrap();
        let got_q = got_q
            .to_host::<m![Cap, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let got_k = got_k
            .to_host::<m![{ Symbol<HeadPairs<Width>> }, Duo, Two, Span, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let expected_row = |kind: usize, row: usize, head: usize| -> [f64; 128] {
            let mut norm = [0.0f64; 128];
            let mean_sq = (0..128)
                .map(|d| f64::from(raw(kind, row, head * 128 + d).to_f32()).powi(2))
                .sum::<f64>()
                / 128.0;
            let inv = (mean_sq + f64::from(eps)).sqrt().recip();
            for d in 0..128 {
                let v = f64::from(raw(kind, row, head * 128 + d).to_f32())
                    * inv
                    * f64::from(gain(kind, d));
                norm[d] = f64::from(bf16::from_f32(v as f32).to_f32());
            }
            let mut out = [0.0f64; 128];
            for d in 0..64 {
                let c = f64::from(low[row * 128 + d].to_f32());
                let s = f64::from(low[row * 128 + 64 + d].to_f32());
                out[d] = norm[d] * c - norm[64 + d] * s;
                out[64 + d] = norm[d] * s + norm[64 + d] * c;
            }
            out
        };
        for row in [
            0usize, 17, 255, 256, 1024, 1280, 1535, 1599, 1700, 2019, 2047,
        ] {
            for head in 0..heads {
                let want = expected_row(0, row, head);
                for d in 0..128 {
                    let got = f64::from(got_q[row * Width::SIZE + head * 128 + d].to_f32());
                    assert!(
                        (got - want[d]).abs() <= 0.05,
                        "Q row {row} head {head} d {d}: got {got}, want {}",
                        want[d]
                    );
                }
            }
        }
        let sources: Vec<usize> = plan.runs().flat_map(|(src, _)| src).collect();
        let cap_keys = Two::SIZE * Span::SIZE;
        for head in 0..heads {
            for key_idx in [
                0usize,
                238,
                239,
                1024,
                1262,
                1582,
                1583,
                1902,
                1903,
                cap_keys - 1,
            ] {
                let base = (head * cap_keys + key_idx) * 128;
                if key_idx < sources.len() {
                    let want = expected_row(1, sources[key_idx], head);
                    for d in 0..128 {
                        let got = f64::from(got_k[base + d].to_f32());
                        assert!(
                            (got - want[d]).abs() <= 0.05,
                            "K head {head} key {key_idx} d {d}: got {got}, want {}",
                            want[d]
                        );
                    }
                } else {
                    for d in 0..128 {
                        assert_eq!(got_k[base + d].to_bits(), 0, "K tail nonzero at {key_idx}");
                    }
                }
            }
        }
    }
}
