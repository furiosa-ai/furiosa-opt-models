//! Joint attention: the queries, keys and values of every chip's rows, gathered, normed and turned
//! by their positions a row block at a time.

use super::EPSILON;
use super::adaln::inverse_roots;
use super::mapping::*;
use crate::Module;

use crate::ops::functional::activation::elementwise::Zero;

use crate::ops::primitives::contramap::{AllGather, InnerTile, TileWindow};
use crate::ops::primitives::fold::dot::rows::ProjectRows;
use crate::ops::primitives::method::{Direct, Main, Pdma, Sub, Tdma};
use crate::ops::primitives::{Contramap, Fold, Interleave, Monoid, ZipWith};

use crate::tensor::mapping::name_copies;
pub(super) use attend::attend;

use furiosa_opt_std::prelude::*;
pub(super) use output::project_attended;

mod attend;
mod output;

type HeadStore = (Heads<JoinedGroups>, Heads<KeyGroups>, ValueHeads);

type QkvOperands<'a> = (&'a QkvPanel, &'a HeadGain, (&'a Rotation, &'a Rotation));

/// Eight row groups of a cluster's value `Lanes`, in turned squares.
type ValueBlock<Lanes> = m![
    ValueHalf,
    KeyGroups / 8 = 1 #{!} 340,
    KeyGroups % 8,
    Row / 8,
    { Lanes },
    Row % 8,
    ValueLanes % 8
];

/// What crosses from one window to the next: the rows of the next two blocks, the lanes of the last
/// block, and the rotated heads of the one before it. The rows cross in DM: a register that enters
/// a loop stays pinned through it, and there are two banks.
type Carried = (QkvRows, QkvRows, Lanes, PartHeads);

/// A block under projection, and the one before it with what its rotation takes.
struct Step {
    register: QkvRegister,
    projected: Lanes,
    heads: PartHeads,
    angles: (AngleRegister, AngleRegister),
}

/// Row tile `tile` of every chip.
pub(super) fn gather_window<Groups: AxisName>(
    device: &mut Device,
    normed: &RowGroups<Groups>,
    tile: usize,
) -> WindowRows {
    let window = TileWindow::<{ GroupTile::SIZE }>(tile);
    let window = Contramap::<Window, AllGather<Pdma>>::new().forward(device, (normed, window));
    // SAFETY: `WindowGroups == ChipAxis * GroupTile` in contiguous order.
    unsafe { window.reshape() }
}

/// Gathers the normed rows and projects them into compact queries, keys and values. Padding keys
/// up to an odd number of spans repeat row tile 0 with zero values, so no row maximum moves.
pub(super) fn project_heads(
    device: &mut Device,
    (weight, gain): (QkvPanelCopies, &HeadNormWeight),
    (normed, windows): (&Hidden, Windows),
    rotation: (&Rotation, &Rotation),
    (row_tiles, live_joined_rows): (usize, usize),
) -> HeadStore {
    let weight: QkvPanel = name_copies(weight);
    let gain = Contramap::<HeadGainCopies, Tdma>::new().forward(device, gain);
    let gain: HeadGain = name_copies(gain);
    let mut heads = (Heads::new(), Heads::new(), ValueHeads::new());
    let operands = (&weight, &gain, rotation);
    let last = row_tiles - 1;
    let (mut even, mut odd) = windows;
    let mut carried = (
        load_block(device, &even, 0),
        load_block(device, &even, 1),
        Zero::<Lanes>::new().forward(device, ()),
        Zero::<PartHeads>::new().forward(device, ()),
    );
    // A window is projected while the next one arrives: once its rows are loaded, it is refilled.
    for pair in 0..row_tiles / 2 {
        let tile = 2 * pair;
        let at = (row_tiles, tile);
        let opened = open_window(device, carried, &even, at, operands, &mut heads);
        even = gather_window(device, normed, last.min(tile + 2));
        carried = close_window(device, opened, &odd, at, operands, &mut heads);
        let at = (row_tiles, tile + 1);
        let opened = open_window(device, carried, &odd, at, operands, &mut heads);
        odd = gather_window(device, normed, last.min(tile + 3));
        carried = close_window(device, opened, &even, at, operands, &mut heads);
    }
    for _ in 0..row_tiles % 2 {
        let at = (row_tiles, last);
        let opened = open_window(device, carried, &even, at, operands, &mut heads);
        carried = close_window(device, opened, &odd, at, operands, &mut heads);
    }
    let last = 2 * ChipAxis::SIZE * row_tiles - 1;
    store_heads(device, &carried.3, last - 1, &mut heads);
    let turned = turn_block(device, &carried.2, last, &mut heads.2);
    let angles = fill_angles(device, rotation, last);
    let turned = rotate_heads(device, &turned, &gain, &angles);
    store_heads(device, &turned, last, &mut heads);
    let (query, mut key, mut value) = heads;

    let spans = key_spans(live_joined_rows);
    let tiles = ChipAxis::SIZE * row_tiles;
    let pad_key = load_strip(device, &key, 0);
    let pad_value = Zero::<ValueTile>::new().forward(device, ());
    for pad in 0..spans * const { KeySpan::SIZE / RowTile::SIZE } - tiles {
        let to = InnerTile::<{ GroupTile::SIZE }>(tiles + pad);
        key = Contramap::<Heads<KeyGroups>, Tdma>::new().forward(device, (key, to, &pad_key));
        value = Contramap::<ValueHeads, Tdma>::new().forward(device, (value, to, &pad_value));
    }
    (query, key, value)
}

fn load_block(device: &mut Device, rows: &WindowRows, block: usize) -> QkvRows {
    let act = Contramap::<QkvRowsCopies, Tdma>::new().forward(device, (rows, block));
    name_copies(act)
}

/// The cosines and sines of row block `block`, in the slices of every head.
fn fill_angles(
    device: &mut Device,
    (cos, sin): (&Rotation, &Rotation),
    block: usize,
) -> (AngleRegister, AngleRegister) {
    let load = |device: &mut Device, table: &Rotation| -> Angles {
        let angle = Contramap::<AngleCopies, Tdma>::new().forward(device, (table, block));
        name_copies(angle)
    };
    let cos = load(device, cos);
    let sin = load(device, sin);
    (
        Contramap::<AngleRegister, Direct<Sub>>::new().forward(device, &cos),
        Contramap::<AngleRegister, Direct<Sub>>::new().forward(device, &sin),
    )
}

fn project_block(device: &mut Device, register: &QkvRegister, weight: &QkvPanel) -> Lanes {
    let mut lanes = Lanes::new();
    ProjectRows::<168>::new().forward(device, (register, weight, lanes.view_mut()));
    lanes
}

fn value_block(
    value: &mut ValueHeads,
    block: usize,
) -> HbmTensorViewMut<'_, bf16, Chip, ValueBlock<m![ValueLanes / 8]>> {
    value
        .view_mut()
        .tile::<m![KeyGroups / 8], 1, ValueBlock<m![ValueLanes / 8]>>(block)
}

/// Packs a block's heads, and stores its values in turned squares of eight rows by eight features.
/// Padding head 7 of each cluster's queries and keys holds a whole value head.
fn turn_block(
    device: &mut Device,
    lanes: &Lanes,
    block: usize,
    value: &mut ValueHeads,
) -> PartHeads {
    // SAFETY: `JointLanes == QueryKey * HeadPad * Kept` in the same order.
    let lanes = unsafe {
        lanes
            .view()
            .reshape::<Chip, BlockCluster, PartSlice, m![Row % 8, Kept]>()
    };
    let whole = lanes
        .clone()
        .tile::<m![Kept], 128, m![Row % 8, Kept = 128 # 168]>(0);
    // SAFETY: the leading 128 features of a part are one head.
    let whole =
        unsafe { whole.reshape::<Chip, BlockCluster, PartSlice, m![Row % 8, Head # 168]>() };
    // `Sub` packs the heads and turns the lanes beside a projection, so each slice's share of a
    // stored head is one run.
    let heads = Contramap::<PartHeads, Direct<Sub>>::new().forward(device, whole);
    let lanes = Contramap::<TurnedLanes, Direct<Sub>>::new().forward(device, lanes);
    let split = lanes
        .view()
        .tile::<m![Kept / 8], 5, m![Kept / 8 = 5 # 21, Row % 8, Kept % 8]>(16);
    // SAFETY: the trailing 40 features of a cluster's 16 parts are its first five value heads.
    let split = unsafe {
        split.reshape::<Chip, BlockCluster, m![ValueHalf, SplitLanes / 40, { BlockGroups }], m![
            SplitLanes % 40 / 8 # 21,
            Row % 8,
            SplitLanes % 8
        ]>()
    };
    let to = value_block(value, block)
        .tile::<m![ValueLanes / 8], 80, ValueBlock<m![ValueLanes / 8 = 80 #{!} 128]>>(0);
    // SAFETY: the first five slots are `SplitLanes`, and `GroupBlock` is `KeyGroups % 8`.
    let to = unsafe {
        to.reshape::<Chip, m![
            ValueHalf,
            1 #{!} 340,
            GroupBlock,
            Row / 8,
            SplitLanes / 8 #{!} 128,
            Row % 8,
            SplitLanes % 8
        ]>()
    };
    split.to_hbm_view(&mut device.tdma, to);

    let whole = lanes
        .view()
        .slice_tile::<m![HeadPad % 8], 1, m![
            QueryKey,
            HeadPad / 8,
            HeadPad % 8 = 1 # 8,
            { BlockGroups }
        ]>(7)
        .tile::<m![Kept / 8], 16, m![Kept / 8 = 16 # 21, Row % 8, Kept % 8]>(0);
    // SAFETY: the two padding parts of a cluster hold its last two value heads.
    let whole = unsafe {
        whole.reshape::<Chip, BlockCluster, m![ValueHalf, ValuePair, 1 # 8, { BlockGroups }], m![
            Head / 8 # 21,
            Row % 8,
            Head % 8
        ]>()
    };
    let to = value_block(value, block)
        .tile::<m![ValueLanes / 8], 32, ValueBlock<m![ValueLanes / 8 = 32 #{!} 128]>>(80);
    // SAFETY: the next two slots are the pair, and `GroupBlock` is `KeyGroups % 8`.
    let to = unsafe {
        to.reshape::<Chip, m![
            ValueHalf,
            1 #{!} 340,
            GroupBlock,
            Row / 8,
            [ValuePair, Head / 8] #{!} 128,
            Row % 8,
            Head % 8
        ]>()
    };
    whole.to_hbm_view(&mut device.tdma, to);

    heads
}

/// Stores a block's rotated queries and keys.
fn store_heads(
    device: &mut Device,
    heads: &PartHeads,
    block: usize,
    (query, key, _): &mut HeadStore,
) {
    store_part(device, heads, 0, query, block);
    store_part(device, heads, 1, key, block);
}

fn store_part<Groups: AxisName>(
    device: &mut Device,
    heads: &PartHeads,
    part: usize,
    into: &mut Heads<Groups>,
    block: usize,
) {
    let part = heads
        .view()
        .slice_tile::<m![QueryKey], 1, m![QueryKey = 1 # 2, HeadPad, { BlockGroups }]>(part);
    // SAFETY: blocks of eight row groups are contiguous.
    let into = unsafe {
        into.view_mut()
            .reshape::<Chip, m![HeadPad, Groups / 8, GroupBlock, Row, Head]>()
    }
    .tile::<m![Groups / 8], 1, m![
        HeadPad,
        Groups / 8 = 1 #{!} (Groups / 8),
        GroupBlock,
        Row,
        Head
    ]>(block);
    part.to_hbm_view(&mut device.tdma, into);
}

/// Projects a block from `register`. Beside it, `Sub` fills the idle register bank with the rows
/// `act` and packs the lanes of block `block`, the one before: its rotation waits for the end of
/// this projection, whose sums hold the vector engine. The rotated heads of the block before that
/// store under this projection, which then need not wait for their buffer.
fn start_step(
    device: &mut Device,
    (register, act): (&QkvRegister, &QkvRows),
    (lanes, turned): &(Lanes, PartHeads),
    (block, turned_block): (usize, usize),
    (weight, _, rotation): QkvOperands,
    heads: &mut HeadStore,
) -> Step {
    let projected = project_block(device, register, weight);
    store_heads(device, turned, turned_block, heads);
    Step {
        projected,
        register: Contramap::<QkvRegister, Direct<Sub>>::new().forward(device, act.view()),
        heads: turn_block(device, lanes, block, &mut heads.2),
        angles: fill_angles(device, rotation, block),
    }
}

/// Loads block `block` of `rows` for the step after the next, and rotates the heads.
fn finish_step(
    device: &mut Device,
    step: Step,
    (rows, block): (&WindowRows, usize),
    (_, gain, _): QkvOperands,
) -> (QkvRegister, QkvRows, (Lanes, PartHeads)) {
    let act = load_block(device, rows, block);
    let turned = rotate_heads(device, &step.heads, gain, &step.angles);
    (step.register, act, (step.projected, turned))
}

/// Where block `at - 2` of the window of row tile `tile` lies among the joined rows. The two before
/// its first are the last of the window before; before the first window they are blocks this pass
/// has yet to write.
fn window_block((row_tiles, tile): (usize, usize), at: usize) -> usize {
    const { assert!(ChipAxis::SIZE == 4) };
    let peer = if at < 2 { 3 } else { at / 2 - 1 };
    let into = 2 * (peer * row_tiles + tile) + at % 2;
    if at < 2 { into - 2 } else { into }
}

/// Projects the window `rows`, two blocks a chip, up to where its last rows are loaded.
fn open_window(
    device: &mut Device,
    (first, second, lanes, turned): Carried,
    rows: &WindowRows,
    window: (usize, usize),
    operands: QkvOperands,
    heads: &mut HeadStore,
) -> Step {
    let mut register = Contramap::<QkvRegister, Direct<Sub>>::new().forward(device, first.view());
    let mut act = second;
    let mut done = (lanes, turned);
    #[unroll]
    for at in 0..6 {
        let blocks = (window_block(window, at + 1), window_block(window, at));
        let step = start_step(device, (&register, &act), &done, blocks, operands, heads);
        (register, act, done) = finish_step(device, step, (rows, at + 2), operands);
    }
    let blocks = (window_block(window, 7), window_block(window, 6));
    start_step(device, (&register, &act), &done, blocks, operands, heads)
}

/// Projects the rest of a window and loads the first two blocks of the `next`.
fn close_window(
    device: &mut Device,
    opened: Step,
    next: &WindowRows,
    window: (usize, usize),
    operands: QkvOperands,
    heads: &mut HeadStore,
) -> Carried {
    let (register, first, done) = finish_step(device, opened, (next, 0), operands);
    let blocks = (window_block(window, 8), window_block(window, 7));
    let step = start_step(device, (&register, &first), &done, blocks, operands, heads);
    let (_, second, (lanes, turned)) = finish_step(device, step, (next, 1), operands);
    (first, second, lanes, turned)
}

fn load_strip<Groups: AxisName>(device: &mut Device, heads: &Heads<Groups>, tile: usize) -> Strip {
    let strip = InnerTile::<{ GroupTile::SIZE }>(tile);
    Contramap::<Strip, Tdma>::new().forward(device, (heads, strip))
}

/// Normalizes a block's heads and rotates them by their rows' angles: `low * cos - high * sin` of a
/// head's halves, then `low * sin + high * cos`.
fn rotate_heads(
    device: &mut Device,
    raw: &PartHeads,
    gain: &HeadGain,
    (cos, sin): &(AngleRegister, AngleRegister),
) -> PartHeads {
    let squares = Fold::<{ Monoid::Mean }, HeadMean, m![Head]>::on(Main, |x| x.square())
        .forward(device, (raw.view(), EPSILON));
    let inverse = inverse_roots(device, &squares);
    let gain = Contramap::<HeadGainRegister, Direct<Sub>>::new().forward(device, gain);
    let heads = ZipWith::<PartHeads>::on(Main, |x, (inverse, gain)| x.mul(inverse).mul1(gain))
        .forward(device, (raw.view(), (&inverse, &gain)));
    let mut turned = PartHeads::new();
    type Turn = ZipWith<HalfHeads, Interleave<m![Row % 8, Head % 64 / 8]>>;
    let half = |half: usize| heads.view().tile::<m![Head / 64], 1, HalfHead>(half);
    let low = turned.view_mut().tile::<m![Head / 64], 1, HalfHeadMut>(0);
    Turn::on(Main, |pair, (cos, sin)| {
        pair.mul(cos, ()).mul1((), sin).zip_sub()
    })
    .forward(device, (half(0), half(1), (cos, sin), low));
    let high = turned.view_mut().tile::<m![Head / 64], 1, HalfHeadMut>(1);
    Turn::on(Main, |pair, (sin, cos)| {
        pair.mul(sin, ()).mul1((), cos).zip_add()
    })
    .forward(device, (half(0), half(1), (sin, cos), high));
    turned
}

/// Key spans that hold `rows` keys: an odd number, and at least the three a tile's steps take.
fn key_spans(rows: usize) -> usize {
    (rows.div_ceil(KeySpan::SIZE) / 2).max(1) * 2 + 1
}
