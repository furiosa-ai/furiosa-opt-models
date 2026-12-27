//! Adaptive layer norm: the modulation of each row group by its modality, and the norms, gates and
//! residuals that take it.

use super::attn::gather_window;
use super::mapping::*;
use super::{BlockWeights, EPSILON};
use crate::Module;
use crate::models::diffusion::minimax_h3::embeddings;
use crate::models::diffusion::minimax_h3::packing::{AUDIO_ROWS, DEFAULT_MAX_TEXT, PARTS};
use crate::ops::functional::activation::Silu;

use crate::ops::functional::attention::packed::Timestep;
use crate::ops::primitives::contramap::AllGather;

use crate::ops::primitives::method::{Direct, Main, Sub, Tdma};
use crate::ops::primitives::{Contramap, Fold, Interleave, Map, Monoid, ZipWith, at, at_mut};
use crate::tensor::map::ConstMapping;
use crate::tensor::mapping::name_copies;

use furiosa_opt_std::prelude::*;

/// The time step, and the modulation table, of each modality.
const VIDEO: (usize, usize) = (0, 0);
const TEXT: (usize, usize) = (0, 1);
const AUDIO: (usize, usize) = (1, 2);

/// Row groups of audio on every chip, and the most of text.
const AUDIO_GROUPS: usize = AUDIO_ROWS / Row::SIZE;
const MAX_TEXT_GROUPS: usize = DEFAULT_MAX_TEXT / (PARTS * Row::SIZE);

pub(super) fn activate_time(
    device: &mut Device,
    bias: &TimeTable,
    time: &EmbeddedTime,
) -> TimeTable {
    // SAFETY: the two names count the same rows and features.
    let time = unsafe {
        time.view()
            .reshape::<Chip, m![Timestep, { Symbol<embeddings::Time> }]>()
    };
    let active = Silu.forward(device, time);
    let mut rows = TimeTable::new();
    bias.view().to_hbm_view(&mut device.tdma, rows.view_mut());
    #[unroll]
    for row in 0..ModRows::SIZE {
        // SAFETY: as above, 96 features at a time.
        let from = unsafe {
            active
                .view()
                .reshape::<Chip, m![2], m![1 # 256], m![TimeStep, Time / 96 = 28, Time % 96]>()
        }
        .tile::<m![TimeStep], 1, m![TimeStep = 1 # 2, Time / 96 = 28, Time % 96]>(row / 4);
        let to = rows
            .view_mut()
            .tile::<m![ModRows], 1, m![ModRows = 1 #{!} 8, Time]>(row)
            .tile::<m![Time / 96], 28, m![ModRows = 1 #{!} 8, Time / 96 = 28 #{!} 32, Time % 96]>(
                0,
            );
        from.to_hbm_view(&mut device.tdma, to);
    }
    rows
}

/// Every chip's copy of the six modulation chunks (shift, scale and gate of each half) of every
/// modality, spread over the row groups that take them.
pub(super) fn modulation(
    device: &mut Device,
    weights: &BlockWeights,
    time: &TimeTable,
    text_groups: usize,
) -> Modulation {
    let t_dm = Contramap::<TimeParts, Tdma>::new().forward(device, time);
    let t_trf = Contramap::<TimeRegister, Direct<Sub>>::new().forward(device, &t_dm);
    let mut local = LocalModulation::new();
    for tile in 0..const { LocalMod::SIZE / 2688 } {
        let w_adaln = Contramap::<AdalnPanel, Tdma>::new().forward(device, (&weights.adaln, tile));
        let mods = Fold::<{ Monoid::Sum }, ModulationPart>::dot(Direct::<Main>::new())
            .forward(device, (&t_trf, &w_adaln));
        let to = local
            .view_mut()
            .tile::<m![LocalMod / 2688], 1, m![ModRows, LocalMod / 2688 = 1 #{!} 9, LocalMod % 2688]>(
                tile,
            );
        mods.view().to_hbm_view(&mut device.tdma, to);
    }
    let mods = Contramap::<FullModulation, AllGather<Tdma>>::new().forward(device, &local);
    spread_groups(device, &mods, text_groups)
}

/// Copies the modulation of `step` and `modality` to the row groups `Run::SIZE * run..` of the
/// leading row tiles, `Run` of them.
fn copy_groups<Run: AxisName>(
    device: &mut Device,
    mods: &FullModulation,
    (step, modality): (usize, usize),
    tiles: &mut ModulationTiles,
    run: usize,
) {
    // SAFETY: `ModRows` is four copies a timestep, and `FullMod == Modality * ModChunks * Width`.
    let from = unsafe {
        mods.view().reshape::<Chip, m![
            1,
            ModRows / ({ Symbol<Run> }),
            GroupTile % ({ Symbol<Run> }),
            Modality,
            ModChunks,
            Width
        ]>()
    };
    let runs = const { GroupTile::SIZE / Run::SIZE };
    let to = at_mut::<
        m![1],
        m![SpanTile],
        m![ModChunks],
        m![GroupTile / ({ Symbol<Run> })],
        m![GroupTile % ({ Symbol<Run> }), Width],
        _,
        _,
        _,
    >(tiles.view_mut(), (run / runs, run % runs));
    let from = at::<
        m![1],
        m![ModRows / ({ Symbol<Run> })],
        m![GroupTile % ({ Symbol<Run> })],
        m![Modality],
        m![ModChunks, Width],
        _,
        _,
        _,
    >(from, (step * const { 4 / Run::SIZE }, modality));
    from.to_hbm_view(&mut device.tdma, to);
}

/// The modulation of every row group of the tiles that hold text or audio, and of a video tile.
fn spread_groups(device: &mut Device, mods: &FullModulation, text_groups: usize) -> Modulation {
    const { assert!(MAX_TEXT_GROUPS + AUDIO_GROUPS <= (SpanTile::SIZE - 1) * GroupTile::SIZE) };
    let audio = text_groups.min(MAX_TEXT_GROUPS);
    let video_tile = (audio + AUDIO_GROUPS).div_ceil(GroupTile::SIZE);
    let mut tiles = ModulationTiles::new();
    for run in 0..(video_tile + 1) * const { GroupTile::SIZE / GroupRun::SIZE } {
        copy_groups::<GroupRun>(device, mods, VIDEO, &mut tiles, run);
    }
    for group in 0..audio {
        copy_groups::<GroupOne>(device, mods, TEXT, &mut tiles, group);
    }
    for group in 0..AUDIO_GROUPS {
        copy_groups::<GroupOne>(device, mods, AUDIO, &mut tiles, audio + group);
    }
    (tiles, video_tile)
}

/// Modulation chunk `chunk` of row tile `tile`, for the slices of a row's statistics.
pub(super) fn rows_param(
    device: &mut Device,
    (mods, video_tile): &Modulation,
    chunk: usize,
    tile: usize,
) -> RowsParam {
    let at = (tile.min(*video_tile), chunk);
    Contramap::<RowsParam, Tdma>::new().forward(device, (mods, at))
}

pub(super) fn rows_gain(device: &mut Device, gain: &NormWeight) -> RowsParam {
    let gain = Contramap::<ParamCopies, Tdma>::new().forward(device, gain);
    name_copies(gain)
}

/// `1 / sqrt(square)` of each row, in registers.
pub(super) fn inverse_roots<C: M, S: M, R: ConstMapping>(
    device: &mut Device,
    squares: &Dm<C, S, R, f32>,
) -> Vrf<C, S, R> {
    Map::<Vrf<C, S, R>>::on(Sub, |square| square.rsqrt()).forward(device, squares.view())
}

/// Every row over its root mean square, times the gain. A slice holds one of a row's 32 parts.
pub(super) fn rows_norm(device: &mut Device, rows: &Rows, gain: &RowsParam) -> Rows {
    let squares = Fold::<{ Monoid::Mean }, RowsMean, m![Width % 168]>::on(Main, |x| x.square())
        .forward(device, (rows.view(), const { EPSILON / 32.0 }));
    let inverse = inverse_roots(device, &squares);
    let gain = Contramap::<ParamRegister, Direct<Sub>>::new().forward(device, gain);
    ZipWith::<Rows>::on(Main, |x, (inverse, gain)| x.mul(inverse).mul1(gain))
        .forward(device, (rows.view(), (&inverse, &gain)))
}

/// `1 + scale` and `shift` in registers.
pub(super) fn fill_params(
    device: &mut Device,
    (scale, shift): (&RowsParam, &RowsParam),
) -> (ParamRegister, ParamRegister) {
    let gain = Map::<ParamRegister>::on(Sub, |scale| scale.add(1.0)).forward(device, scale.view());
    let bias = Contramap::<ParamRegister, Direct<Sub>>::new().forward(device, shift.view());
    (gain, bias)
}

/// Which rows of a row tile hold a token.
pub(super) fn fill_keep(device: &mut Device, keep: &KeepTile) -> KeepRegister {
    let keep: Vrf<TileCluster, m![GroupTile % 8, 32], m![Row, Ones]> =
        Contramap::<Vrf<_, _, _>, Direct<Sub>>::new().forward(device, keep);
    // SAFETY: every lane and every feature part holds the same copy.
    unsafe { keep.reshape() }
}

/// Normalizes every row tile. The exchanges of the first two run under the others, so both windows
/// are there when the projections start.
pub(super) fn norm_input(
    device: &mut Device,
    (gain, keep, mods): (&NormWeight, &Keep, &Modulation),
    input: &Hidden,
    row_tiles: usize,
) -> (Hidden, Windows) {
    let gain = rows_gain(device, gain);
    let last = row_tiles - 1;
    let load = |device: &mut Device, tile: usize| {
        let shift = rows_param(device, mods, 0, tile);
        let scale = rows_param(device, mods, 1, tile);
        let keep = Contramap::<KeepTile, Tdma>::new().forward(device, (keep, tile));
        let rows = Contramap::<Rows, Tdma>::new().forward(device, (input, tile));
        (rows, shift, scale, keep)
    };
    let norm = |device: &mut Device,
                (rows, shift, scale, keep): &(Rows, RowsParam, RowsParam, KeepTile)|
     -> Rows {
        let keep = fill_keep(device, keep);
        let rows = rows_norm(device, rows, &gain);
        let (gain, bias) = fill_params(device, (scale, shift));
        ZipWith::<Rows>::on(Main, |row, (gain, bias, keep)| {
            row.mul(gain).add(bias).mul1(keep)
        })
        .forward(device, (rows.view(), (&gain, &bias, &keep)))
    };
    let store = |device: &mut Device, normed: Hidden, tile: usize, rows: &Rows| {
        Contramap::<Hidden, Tdma>::new().forward(device, (normed, tile, rows))
    };
    // The rows of an early exchange lie in a buffer of their own, which no later store touches.
    let exchange = |device: &mut Device, rows: &Rows| -> WindowRows {
        let alone = RowGroups::<GroupTile>::new();
        let alone =
            Contramap::<RowGroups<GroupTile>, Tdma>::new().forward(device, (alone, 0, rows));
        gather_window(device, &alone, 0)
    };
    let first = load(device, 0);
    let first = norm(device, &first);
    let normed = store(device, Hidden::new(), 0, &first);
    let second = load(device, 1.min(last));
    let second = norm(device, &second);
    let mut normed = store(device, normed, 1.min(last), &second);
    let windows = (exchange(device, &first), exchange(device, &second));
    // The next tile loads while this one is normed.
    let mut even = load(device, 2.min(last));
    for pair in 1..row_tiles / 2 {
        let odd = load(device, 2 * pair + 1);
        let rows = norm(device, &even);
        normed = store(device, normed, 2 * pair, &rows);
        even = load(device, last.min(2 * pair + 2));
        let rows = norm(device, &odd);
        normed = store(device, normed, 2 * pair + 1, &rows);
    }
    for _ in 0..row_tiles % 2 {
        let rows = norm(device, &even);
        normed = store(device, normed, last, &rows);
    }
    (normed, windows)
}

/// `rows * gate + base`. The streams turn every seven packets: each turn waits for the vector
/// engine, whose 32-line register cache holds the gate's 21 lines and a run beside them.
pub(super) fn scale_add<S: M>(
    device: &mut Device,
    rows: &Dm<TileCluster, S, m![Row, Width % 168]>,
    gate: &Vrf<TileCluster, S, m![Width % 168]>,
    base: &Dm<TileCluster, S, m![Row, Width % 168]>,
) -> Dm<TileCluster, S, m![Row, Width % 168]> {
    type Sum<S> = Dm<TileCluster, S, m![Row, Width % 168]>;
    type Runs = Interleave<m![Row, Width % 168 / 56], m![Width % 56 / 8]>;
    ZipWith::<Sum<S>, Runs>::on(Main, |pair, gate| pair.mul(gate, ()).zip_add())
        .forward(device, (rows.view(), base.view(), gate))
}
