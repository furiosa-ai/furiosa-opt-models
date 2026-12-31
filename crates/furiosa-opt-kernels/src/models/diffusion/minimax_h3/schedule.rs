//! The denoiser's joint blocks as one flat program, with exact softmax attention.
//!
//! - The clusters split a tile's rows and share every weight. A register of 64 rows meets each
//!   weight, and the slices of 32 input parts sum their partials.

use self::attend::Tiles;
use super::block::mapping::*;
use super::block::{BlockWeights, Enter, Leave, Request};
use super::denoiser::Denoiser;
use super::embeddings;
use crate::functional::shape::packed::Timestep;
use crate::modules::activation::Silu;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::{AllGather, Fill};
use crate::primitives::hardware::ve::{Packets, Turned};
use crate::primitives::order::Lanes as _;
use crate::primitives::reduce::{Along, SliceReduce};
use crate::primitives::stage::Stash;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Contract, Map, Reduce, Transport, ZipWith, contract, contramap, map, reduce, zip_with,
};
use crate::tensor::{alloc, layout::SizeOf, memory, prelude::*};
use crate::{Module, Scheduled};
use core::marker::PhantomData;

mod attend;

const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };
const EPSILON: f32 = 1e-5;
/// `1 / sqrt(Head)`.
const SCALE: f32 = core::f32::consts::FRAC_1_SQRT_2 / 8.0;
const _: () = assert!(Head::SIZE == 128);

/// One place of the axes `A` and `B` of `[L, A, N, B, R]`.
type Place<L, A, N, B, R> = m![
    { L },
    { A } = 1 # ({ Symbol<SizeOf<A>> }),
    { N },
    { B } = 1 # ({ Symbol<SizeOf<B>> }),
    { R }
];
type PlaceMut<L, A, N, B, R> = m![
    { L },
    { A } = 1 #{!} ({ Symbol<SizeOf<A>> }),
    { N },
    { B } = 1 #{!} ({ Symbol<SizeOf<B>> }),
    { R }
];

/// The time step, and the modulation table, of each modality.
const VIDEO: (usize, usize) = (0, 0);
const TEXT: (usize, usize) = (0, 1);
const AUDIO: (usize, usize) = (1, 2);

impl Module<(&Request, &Packed, &EmbeddedTime)> for Scheduled<Denoiser<memory::Dram>> {
    type Output = Packed;

    const TOPOLOGY: Topology = TOPOLOGY;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (request, input, time): (&Request, &Packed, &EmbeddedTime),
    ) -> Packed {
        let (mut hidden, table) = Enter.forward(device, (request, input, time));
        for block in &self.0.blocks {
            hidden = block.forward(device, (request, &hidden, &table));
        }
        Leave.forward(device, (request, &hidden))
    }
}

impl Module<(&Request, &Hidden, &TimeTable)> for BlockWeights {
    type Output = Hidden;

    const TOPOLOGY: Topology = TOPOLOGY;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (request, input, time): (&Request, &Hidden, &TimeTable),
    ) -> Hidden {
        let weights = self;
        let live_joined_rows = request.joined_rows.extent::<m![JoinedCap]>();
        let row_tiles = request
            .local_rows
            .extent::<m![LocalCap]>()
            .div_ceil(RowTile::SIZE);
        let text_groups = request.text_groups.extent::<m![LocalGroups]>();

        // # Adaptive modulation
        let mods: Modulation = device.scope("modulation", |device| {
            // The six modulation chunks (shift, scale and gate of each half) of every modality, a
            // chip's share at a time.
            let t_dm = contramap::<TimeParts, { Transport::Tdma }, (), _>(device, time);
            let t_trf =
                contramap::<TimeRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, &t_dm);
            let mut local = alloc::<LocalModulation>();
            for tile in 0..const { LocalMod::SIZE / 2688 } {
                let panel = weights.adaln.view().tile::<m![LocalMod / 2688], 1, m![
                    LocalMod / 2688 = 1 # 9,
                    { ModCluster },
                    LocalMod % 1344 / 168,
                    Time / 96,
                    LocalMod % 168,
                    Time % 96
                ]>(tile);
                let w_adaln = contramap::<AdalnPanel, { Transport::Tdma }, (), _>(device, panel);
                let mods = contract(
                    device,
                    Contract::<ModulationPart, { Transport::Direct(Tu::Main) }>::new(),
                    (&t_trf, &w_adaln),
                );
                let to = local
                    .view_mut()
                    .tile::<m![LocalMod / 2688], 1, LocalModTile>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (mods.view(), to));
            }
            let mods = contramap::<FullModulation, { Transport::Tdma }, AllGather, _>(
                device,
                local.view(),
            );

            // Spread over the row groups of the tiles that hold text or audio, and of a video tile.
            let of_runs = mods.view().relabel::<Chip, m![
                1,
                ModRows / GroupRun,
                GroupTile % GroupRun,
                Modality,
                ModChunks,
                Width
            ]>();
            let of_groups = mods.view().relabel::<Chip, m![
                1,
                ModRows / GroupOne,
                GroupTile % GroupOne,
                Modality,
                ModChunks,
                Width
            ]>();
            let audio = text_groups.min(MAX_TEXT_GROUPS);
            let video_tile = (audio + AUDIO_GROUPS).div_ceil(GroupTile::SIZE);
            let mut tiles = alloc::<ModulationTiles>();
            for run in 0..(video_tile + 1) * const { GroupTile::SIZE / GroupRun::SIZE } {
                let runs = const { GroupTile::SIZE / GroupRun::SIZE };
                let to = at_mut::<
                    m![1],
                    m![SpanTile],
                    m![ModChunks],
                    m![GroupTile / GroupRun],
                    m![GroupTile % GroupRun, Width],
                    _,
                    _,
                    _,
                >(tiles.view_mut(), (run / runs, run % runs));
                let (step, modality) = VIDEO;
                let from = at::<
                    m![1],
                    m![ModRows / GroupRun],
                    m![GroupTile % GroupRun],
                    m![Modality],
                    m![ModChunks, Width],
                    _,
                    _,
                    _,
                >(
                    of_runs.clone(),
                    (step * const { 4 / GroupRun::SIZE }, modality),
                );
                contramap::<_, { Transport::Tdma }, (), _>(device, (from, to));
            }
            for group in 0..audio {
                let to = at_mut::<
                    m![1],
                    m![SpanTile],
                    m![ModChunks],
                    m![GroupTile / GroupOne],
                    m![GroupTile % GroupOne, Width],
                    _,
                    _,
                    _,
                >(
                    tiles.view_mut(),
                    (group / GroupTile::SIZE, group % GroupTile::SIZE),
                );
                let (step, modality) = TEXT;
                let from = at::<
                    m![1],
                    m![ModRows / GroupOne],
                    m![GroupTile % GroupOne],
                    m![Modality],
                    m![ModChunks, Width],
                    _,
                    _,
                    _,
                >(
                    of_groups.clone(),
                    (step * const { 4 / GroupOne::SIZE }, modality),
                );
                contramap::<_, { Transport::Tdma }, (), _>(device, (from, to));
            }
            for group in 0..AUDIO_GROUPS {
                let group = audio + group;
                let to = at_mut::<
                    m![1],
                    m![SpanTile],
                    m![ModChunks],
                    m![GroupTile / GroupOne],
                    m![GroupTile % GroupOne, Width],
                    _,
                    _,
                    _,
                >(
                    tiles.view_mut(),
                    (group / GroupTile::SIZE, group % GroupTile::SIZE),
                );
                let (step, modality) = AUDIO;
                let from = at::<
                    m![1],
                    m![ModRows / GroupOne],
                    m![GroupTile % GroupOne],
                    m![Modality],
                    m![ModChunks, Width],
                    _,
                    _,
                    _,
                >(
                    of_groups.clone(),
                    (step * const { 4 / GroupOne::SIZE }, modality),
                );
                contramap::<_, { Transport::Tdma }, (), _>(device, (from, to));
            }
            (tiles, video_tile)
        });
        let (mods, video_tile) = &mods;
        // The projection weights land under the norms, which leave the data memory almost empty.
        let qkv =
            contramap::<QkvPanelCopies, { Transport::Tdma }, (), _>(device, &weights.qkv_proj);

        // # Input norm
        let (normed, even_window, odd_window) = device.scope("norm_input", |device| {
            // The exchanges of the first two tiles run under the others, so both windows are there
            // when the projections start.
            let gain = contramap::<ParamCopies, { Transport::Tdma }, (), _>(device, &weights.norm1);
            let gain: RowsParam = gain.relabel();
            let last = row_tiles - 1;
            let load = |device: &mut Device, tile: usize| {
                let at = tile.min(*video_tile);
                let shift = contramap::<RowsParam, { Transport::Tdma }, (), _>(
                    device,
                    modulation(mods, at, 0),
                );
                let scale = contramap::<RowsParam, { Transport::Tdma }, (), _>(
                    device,
                    modulation(mods, at, 1),
                );
                let keep = contramap::<KeepTile, { Transport::Tdma }, (), _>(
                    device,
                    (&request.keep, tile),
                );
                let rows = contramap::<Rows, { Transport::Tdma }, (), _>(device, (input, tile));
                (rows, shift, scale, keep)
            };
            // `(x / rms(x) * gain * (1 + scale) + shift) * keep`.
            let norm = |device: &mut Device,
                        (rows, shift, scale, keep): &(Rows, RowsParam, RowsParam, KeepTile)|
             -> Rows {
                let keep =
                    contramap::<KeepCopies, { Transport::Direct(Tu::Sub) }, (), _>(device, keep);
                // SAFETY: every lane and every feature part holds the same copy.
                let keep: KeepRegister = unsafe { keep.reshape() };
                let rows: Rows = {
                    let squares = mean_square(device, rows);
                    let inverse = map(
                        device,
                        Map::<RowsRoot, (), { Tu::Sub }>::on(|square| square.rsqrt()),
                        squares.view(),
                    );
                    let gain = contramap::<ParamRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &gain,
                    );
                    zip_with(
                        device,
                        ZipWith::<Rows>::on(|x, (inverse, gain)| x.mul(inverse).mul1(gain)),
                        (rows.view(), (&inverse, &gain)),
                    )
                };
                let gain = map(
                    device,
                    Map::<ParamRegister, (), { Tu::Sub }>::on(|scale| scale.add(1.0)),
                    scale.view(),
                );
                let bias = contramap::<ParamRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    shift.view(),
                );
                zip_with(
                    device,
                    ZipWith::<Rows>::on(|row, (gain, bias, keep)| {
                        row.mul(gain).add(bias).mul1(keep)
                    }),
                    (rows.view(), (&gain, &bias, &keep)),
                )
            };
            let first = load(device, 0);
            let first = norm(device, &first);
            let normed = contramap::<Hidden, { Transport::Tdma }, (), _>(
                device,
                (alloc::<Hidden>(), 0, &first),
            );
            let second = load(device, 1.min(last));
            let second = norm(device, &second);
            let mut normed = contramap::<Hidden, { Transport::Tdma }, (), _>(
                device,
                (normed, 1.min(last), &second),
            );
            // The rows of an early exchange lie in a buffer of their own, which no later store
            // touches.
            let even_window: Window = {
                let alone = alloc::<RowGroups<GroupTile>>();
                let alone = contramap::<RowGroups<GroupTile>, { Transport::Tdma }, (), _>(
                    device,
                    (alone, 0, &first),
                );
                contramap::<Window, { Transport::Pdma }, AllGather, _>(
                    device,
                    group_tile(&alone, 0),
                )
            };
            let odd_window: Window = {
                let alone = alloc::<RowGroups<GroupTile>>();
                let alone = contramap::<RowGroups<GroupTile>, { Transport::Tdma }, (), _>(
                    device,
                    (alone, 0, &second),
                );
                contramap::<Window, { Transport::Pdma }, AllGather, _>(
                    device,
                    group_tile(&alone, 0),
                )
            };
            // The next tile loads while this one is normed.
            let mut even = load(device, 2.min(last));
            for pair in 1..row_tiles / 2 {
                let odd = load(device, 2 * pair + 1);
                let rows = norm(device, &even);
                normed = contramap::<Hidden, { Transport::Tdma }, (), _>(
                    device,
                    (normed, 2 * pair, &rows),
                );
                even = load(device, last.min(2 * pair + 2));
                let rows = norm(device, &odd);
                normed = contramap::<Hidden, { Transport::Tdma }, (), _>(
                    device,
                    (normed, 2 * pair + 1, &rows),
                );
            }
            for _ in 0..row_tiles % 2 {
                let rows = norm(device, &even);
                normed =
                    contramap::<Hidden, { Transport::Tdma }, (), _>(device, (normed, last, &rows));
            }
            (normed, even_window, odd_window)
        });

        // # Query, key and value heads, normed and turned by their positions a row block at a time
        let (query, key, value) = device.scope("project_heads", |device| {
            let weight: QkvPanel = qkv.relabel();
            let gain =
                contramap::<HeadGainCopies, { Transport::Tdma }, (), _>(device, &weights.qk_norm);
            let gain: HeadGain = gain.relabel();
            let mut heads: HeadStore = (
                alloc::<Heads<_>>(),
                alloc::<Heads<_>>(),
                alloc::<ValueHeads>(),
            );

            // Stores a block's rotated queries and keys.
            let store = |device: &mut Device,
                         turned: &PartHeads,
                         block: usize,
                         (query, key, _): &mut HeadStore| {
                let part = turned.view().slice_tile::<m![QueryKey], 1, HeadsOf>(0);
                let into = query
                    .view_mut()
                    .relabel::<Chip, HeadBlocks<JoinedGroups>>()
                    .tile::<m![JoinedGroups / 8], 1, HeadBlock<JoinedGroups>>(block);
                contramap::<_, { Transport::Tdma }, (), _>(device, (part, into));
                let part = turned.view().slice_tile::<m![QueryKey], 1, HeadsOf>(1);
                let into = key
                    .view_mut()
                    .relabel::<Chip, HeadBlocks<KeyGroups>>()
                    .tile::<m![KeyGroups / 8], 1, HeadBlock<KeyGroups>>(block);
                contramap::<_, { Transport::Tdma }, (), _>(device, (part, into));
            };
            // Packs a block's heads, and stores its values in turned squares of eight rows by eight
            // features. Padding head 7 of each cluster's queries and keys holds a whole value head.
            let turn = |device: &mut Device,
                        lanes: &Lanes,
                        block: usize,
                        value: &mut ValueHeads|
             -> PartHeads {
                let lanes = lanes
                    .view()
                    .relabel::<Chip, BlockCluster, PartSlice, m![Row % 8, Kept]>();
                let whole = lanes
                    .clone()
                    .tile::<m![Kept], 128, m![Row % 8, Kept = 128 # 168]>(0);
                // SAFETY: the leading 128 features of a part are one head.
                let whole = unsafe {
                    whole.reshape::<Chip, BlockCluster, PartSlice, m![Row % 8, Head # 168]>()
                };
                // `Sub` packs the heads and turns the lanes beside a projection, so each slice's
                // share of a stored head is one run.
                let heads =
                    contramap::<PartHeads, { Transport::Direct(Tu::Sub) }, (), _>(device, whole);
                let lanes =
                    contramap::<TurnedLanes, { Transport::Direct(Tu::Sub) }, (), _>(device, lanes);
                let split = lanes
                    .view()
                    .tile::<m![Kept / 8], 5, m![Kept / 8 = 5 # 21, Row % 8, Kept % 8]>(16);
                // SAFETY: the last 40 features of a cluster's 16 parts are its first five value heads.
                let split = unsafe {
                    split.reshape::<Chip, BlockCluster, SplitSlice, m![
                        SplitLanes % 40 / 8 # 21,
                        Row % 8,
                        SplitLanes % 8
                    ]>()
                };
                let to = value
                    .view_mut()
                    .tile::<m![KeyGroups / 8], 1, ValueBlock<m![ValueLanes / 8]>>(block)
                    .tile::<m![ValueLanes / 8], 80, ValueBlock<SplitHeads>>(0);
                // SAFETY: the first five slots are `SplitLanes`, a block's groups `GroupBlock`.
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
                contramap::<_, { Transport::Tdma }, (), _>(device, (split, to));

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
                    whole.reshape::<Chip, BlockCluster, PairSlice, m![
                        Head / 8 # 21,
                        Row % 8,
                        Head % 8
                    ]>()
                };
                let to = value
                    .view_mut()
                    .tile::<m![KeyGroups / 8], 1, ValueBlock<m![ValueLanes / 8]>>(block)
                    .tile::<m![ValueLanes / 8], 32, ValueBlock<PairHeads>>(80);
                let to = to.relabel::<Chip, m![
                    ValueHalf,
                    1 #{!} 340,
                    GroupBlock,
                    Row / 8,
                    [ValuePair, Head / 8] #{!} 128,
                    Row % 8,
                    Head % 8
                ]>();
                contramap::<_, { Transport::Tdma }, (), _>(device, (whole, to));

                heads
            };
            // The gain of the heads' norm, and the cosines and sines of a row block in the slices of
            // every head.
            let turns = |device: &mut Device, block: usize| -> Turns {
                let cos = contramap::<AngleCopies, { Transport::Tdma }, (), _>(
                    device,
                    (&request.cos, block),
                );
                let cos: Angles = cos.relabel();
                let sin = contramap::<AngleCopies, { Transport::Tdma }, (), _>(
                    device,
                    (&request.sin, block),
                );
                let sin: Angles = sin.relabel();
                Turns {
                    cos: contramap::<AngleRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &cos,
                    ),
                    sin: contramap::<AngleRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &sin,
                    ),
                    gain: contramap::<HeadGainRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &gain,
                    ),
                }
            };
            // Normalizes a block's heads and rotates them by their rows' angles: `low * cos - high
            // * sin` of a head's halves, then `low * sin + high * cos`.
            let rotate = |device: &mut Device,
                          raw: &PartHeads,
                          Turns { cos, sin, gain }: &Turns|
             -> PartHeads {
                type Turn = ZipWith<HalfHeads, Interleave<m![Row % 8, Head % 64 / 8]>>;
                let squares = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        HeadMean,
                        Along<
                            Head,
                            Packets<
                                m![Row % 8, Head / 8],
                                m![Head % 8],
                                m![Head % 8],
                                m![Row % 8, Head / 16],
                                m![Head % 16],
                            >,
                            m![Row % 8],
                            Turned<m![Row % 8 / 2], m![Row % 8 % 2]>,
                        >,
                    >::on(
                        |x| x.fours().square(),
                        |sum| sum.div(const { Head::SIZE as f32 }).pad().plus(EPSILON),
                    ),
                    raw.view(),
                );
                let inverse = map(
                    device,
                    Map::<HeadRoot, (), { Tu::Sub }>::on(|square| square.rsqrt()),
                    squares.view(),
                );
                let heads = zip_with(
                    device,
                    ZipWith::<PartHeads>::on(|x, (inverse, gain)| x.mul(inverse).mul1(gain)),
                    (raw.view(), (&inverse, gain)),
                );
                let mut turned = alloc::<PartHeads>();
                let half = |half: usize| heads.view().tile::<m![Head / 64], 1, HalfHead>(half);
                let low = turned.view_mut().tile::<m![Head / 64], 1, HalfHeadMut>(0);
                zip_with(
                    device,
                    Turn::with(|pair, (cos, sin)| pair.mul(cos, ()).mul1((), sin).zip_sub()),
                    (half(0), half(1), (cos, sin), low),
                );
                let high = turned.view_mut().tile::<m![Head / 64], 1, HalfHeadMut>(1);
                zip_with(
                    device,
                    Turn::with(|pair, (sin, cos)| pair.mul(sin, ()).mul1((), cos).zip_add()),
                    (half(0), half(1), (sin, cos), high),
                );
                turned
            };
            // Projects a block from `register`. Beside it, `Sub` fills the idle register bank with
            // the rows `act` and packs the lanes of block `block`, the one before: its rotation
            // waits for the end of this projection, whose sums hold the vector engine. The rotated
            // heads of the block before that store under this projection, which then need not wait
            // for their buffer.
            let start = |device: &mut Device,
                         (register, act): (&QkvRegister, &QkvRows),
                         (lanes, turned): &(Lanes, PartHeads),
                         (block, turned_block): (usize, usize),
                         heads: &mut HeadStore|
             -> Step {
                let mut projected = alloc::<Lanes>();
                project::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    register,
                    &weight,
                    projected.view_mut(),
                );
                store(device, turned, turned_block, heads);
                Step {
                    projected,
                    register: contramap::<QkvRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        act.view(),
                    ),
                    heads: turn(device, lanes, block, &mut heads.2),
                    turns: turns(device, block),
                }
            };
            // Loads block `block` of `rows` for the step after the next, and rotates the heads.
            let finish = |device: &mut Device,
                          step: Step,
                          (rows, block): (&WindowRows, usize)|
             -> (QkvRegister, QkvRows, (Lanes, PartHeads)) {
                let act =
                    contramap::<QkvRowsCopies, { Transport::Tdma }, (), _>(device, (rows, block))
                        .relabel();
                let turned = rotate(device, &step.heads, &step.turns);
                (step.register, act, (step.projected, turned))
            };

            // What crosses from one window to the next: the rows of the next two blocks, the lanes
            // of the last block, and the rotated heads of the one before it. The rows cross in DM:
            // a register that enters a loop stays pinned through it, and there are two banks.
            let last = row_tiles - 1;
            // SAFETY: `WindowGroups == ChipAxis * GroupTile` in contiguous order.
            let (mut even, mut odd): (WindowRows, WindowRows) =
                (unsafe { even_window.reshape() }, unsafe {
                    odd_window.reshape()
                });
            let mut carried: (QkvRows, QkvRows, Lanes, PartHeads) = (
                contramap::<QkvRowsCopies, { Transport::Tdma }, (), _>(device, (&even, 0))
                    .relabel(),
                contramap::<QkvRowsCopies, { Transport::Tdma }, (), _>(device, (&even, 1))
                    .relabel(),
                contramap::<_, { Transport::Direct(Tu::Sub) }, (), _>(device, Fill::<0>),
                contramap::<_, { Transport::Direct(Tu::Sub) }, (), _>(device, Fill::<0>),
            );
            // A window is projected while the next one arrives: once its rows are loaded, it is
            // refilled.
            for pair in 0..row_tiles / 2 {
                let tile = 2 * pair;
                let window = (row_tiles, tile);
                let opened = {
                    let (first, second, lanes, turned) = carried;
                    let mut register =
                        contramap::<QkvRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                            device,
                            first.view(),
                        );
                    let mut act = second;
                    let mut done = (lanes, turned);
                    #[unroll]
                    for at in 0..6 {
                        let blocks = (window_block(window, at + 1), window_block(window, at));
                        let step = start(device, (&register, &act), &done, blocks, &mut heads);
                        (register, act, done) = finish(device, step, (&even, at + 2));
                    }
                    let blocks = (window_block(window, 7), window_block(window, 6));
                    start(device, (&register, &act), &done, blocks, &mut heads)
                };
                even = {
                    let window = contramap::<Window, { Transport::Pdma }, AllGather, _>(
                        device,
                        group_tile(&normed, last.min(tile + 2)),
                    );
                    // SAFETY: `WindowGroups == ChipAxis * GroupTile` in contiguous order.
                    unsafe { window.reshape() }
                };
                carried = {
                    let (register, first, done) = finish(device, opened, (&odd, 0));
                    let blocks = (window_block(window, 8), window_block(window, 7));
                    let step = start(device, (&register, &first), &done, blocks, &mut heads);
                    let (_, second, (lanes, turned)) = finish(device, step, (&odd, 1));
                    (first, second, lanes, turned)
                };

                let window = (row_tiles, tile + 1);
                let opened = {
                    let (first, second, lanes, turned) = carried;
                    let mut register =
                        contramap::<QkvRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                            device,
                            first.view(),
                        );
                    let mut act = second;
                    let mut done = (lanes, turned);
                    #[unroll]
                    for at in 0..6 {
                        let blocks = (window_block(window, at + 1), window_block(window, at));
                        let step = start(device, (&register, &act), &done, blocks, &mut heads);
                        (register, act, done) = finish(device, step, (&odd, at + 2));
                    }
                    let blocks = (window_block(window, 7), window_block(window, 6));
                    start(device, (&register, &act), &done, blocks, &mut heads)
                };
                odd = {
                    let window = contramap::<Window, { Transport::Pdma }, AllGather, _>(
                        device,
                        group_tile(&normed, last.min(tile + 3)),
                    );
                    // SAFETY: `WindowGroups == ChipAxis * GroupTile` in contiguous order.
                    unsafe { window.reshape() }
                };
                carried = {
                    let (register, first, done) = finish(device, opened, (&even, 0));
                    let blocks = (window_block(window, 8), window_block(window, 7));
                    let step = start(device, (&register, &first), &done, blocks, &mut heads);
                    let (_, second, (lanes, turned)) = finish(device, step, (&even, 1));
                    (first, second, lanes, turned)
                };
            }
            for _ in 0..row_tiles % 2 {
                let window = (row_tiles, last);
                let opened = {
                    let (first, second, lanes, turned) = carried;
                    let mut register =
                        contramap::<QkvRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                            device,
                            first.view(),
                        );
                    let mut act = second;
                    let mut done = (lanes, turned);
                    #[unroll]
                    for at in 0..6 {
                        let blocks = (window_block(window, at + 1), window_block(window, at));
                        let step = start(device, (&register, &act), &done, blocks, &mut heads);
                        (register, act, done) = finish(device, step, (&even, at + 2));
                    }
                    let blocks = (window_block(window, 7), window_block(window, 6));
                    start(device, (&register, &act), &done, blocks, &mut heads)
                };
                carried = {
                    let (register, first, done) = finish(device, opened, (&odd, 0));
                    let blocks = (window_block(window, 8), window_block(window, 7));
                    let step = start(device, (&register, &first), &done, blocks, &mut heads);
                    let (_, second, (lanes, turned)) = finish(device, step, (&odd, 1));
                    (first, second, lanes, turned)
                };
            }
            let last = 2 * ChipAxis::SIZE * row_tiles - 1;
            store(device, &carried.3, last - 1, &mut heads);
            let turned = turn(device, &carried.2, last, &mut heads.2);
            let turns = turns(device, last);
            let turned = rotate(device, &turned, &turns);
            store(device, &turned, last, &mut heads);

            // Padding keys up to an odd number of spans repeat row tile 0 with zero values, so no
            // row maximum moves.
            let (query, mut key, mut value) = heads;
            let tiles = ChipAxis::SIZE * row_tiles;
            let first = key
                .view()
                .relabel::<Chip, m![HeadPad, KeyGroups / GroupTile, GroupTile, Row, Head]>()
                .tile::<m![KeyGroups / GroupTile], 1, m![
                    HeadPad,
                    KeyGroups / GroupTile = 1 # (KeyGroups / GroupTile),
                    GroupTile,
                    Row,
                    Head
                ]>(0);
            let pad_key = contramap::<Strip, { Transport::Tdma }, (), _>(device, first);
            let pad_value: ValueTile =
                contramap::<_, { Transport::Direct(Tu::Sub) }, (), _>(device, Fill::<0>);
            for pad in
                0..key_spans(live_joined_rows) * const { KeySpan::SIZE / RowTile::SIZE } - tiles
            {
                let to = key_tile_mut(&mut key, tiles + pad);
                contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    (pad_key.view(), to),
                );
                let to = key_tile_mut(&mut value, tiles + pad);
                contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    (pad_value.view(), to),
                );
            }
            (query, key, value)
        });

        // # Softmax over an odd number of key spans
        let attended = device.scope("attend", |device| {
            let tails = live_joined_rows.div_ceil(QueryTail::SIZE);
            let (heads, visible) = (&(query, key, value), &request.visible);
            let spans = key_spans(live_joined_rows);
            // Whole query tiles hold one head slot each, the tails four.
            let whole = Tiles::<HeadOne, m![8]> {
                heads,
                visible,
                spans,
                first: 0,
                count: tails / 4 * const { ClusterHeads::SIZE.div_ceil(HeadOne::SIZE) },
                slots: PhantomData,
            };
            // Full capacity leaves no tail, and a chain of no tiles still reads its first.
            let first = (tails / 4 * 4).min(const { JoinedCap::SIZE / QueryTail::SIZE - 1 });
            let rest = Tiles::<HeadQuad, m![2]> {
                heads,
                visible,
                spans,
                first,
                count: tails % 4 * const { ClusterHeads::SIZE.div_ceil(HeadQuad::SIZE) },
                slots: PhantomData,
            };
            let mut attended = alloc::<JoinedHeads>();
            if weights.bounded.extent::<m![1]>() == 0 {
                attended = whole.attend_online(device, attended);
                attended = rest.attend_online(device, attended);
            } else {
                attended = whole.attend_bounded(device, attended);
                attended = rest.attend_bounded(device, attended);
            }
            attended
        });

        // # Output projection of the attended rows, back on the chip that owns them
        let (residual, normed, gate_weight) = device.scope("project_attended", |device| {
            let gain = contramap::<ParamCopies, { Transport::Tdma }, (), _>(device, &weights.norm2);
            let gain: RowsParam = gain.relabel();
            let weight =
                contramap::<OutPanelCopies, { Transport::Tdma }, (), _>(device, &weights.out_proj);
            let weight: OutPanel = weight.relabel();

            let (mut residual, mut normed) = (alloc::<Hidden>(), alloc::<Hidden>());
            let last = row_tiles - 1;
            // Copies compact row tile `tile` of every chip to the rows its owner holds.
            let own = |device: &mut Device, tile: usize| -> OwnedTile {
                let mut owned = alloc::<OwnedTile>();
                for peer in 0..Source::SIZE {
                    let from = peer * row_tiles + tile.min(last);
                    let rows = attended
                        .view()
                        .tile::<m![JoinedGroups / 16], 1, m![
                            JoinedGroups / 16 = 1 # 160,
                            JoinedGroups % 16,
                            HeadSlot,
                            { HeadCluster },
                            Head / 32,
                            Row,
                            Head % 32
                        ]>(from)
                        .tile::<m![HeadSlot], 7, m![
                            JoinedGroups / 16 = 1 # 160,
                            JoinedGroups % 16,
                            HeadSlot = 7 # 8,
                            { HeadCluster },
                            Head / 32,
                            Row,
                            Head % 32
                        ]>(0);
                    let into = owned
                        .view_mut()
                        .relabel::<Chip, m![
                            Source,
                            JoinedGroups % 16,
                            HeadSlot = 7,
                            { HeadCluster },
                            Head / 32,
                            Row,
                            Head % 32
                        ]>()
                        .tile::<m![Source], 1, m![
                            Source = 1 #{!} 4,
                            JoinedGroups % 16,
                            HeadSlot = 7,
                            { HeadCluster },
                            Head / 32,
                            Row,
                            Head % 32
                        ]>(peer);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (rows, into));
                }
                owned
            };
            let exchange = |device: &mut Device, owned: &OwnedTile| -> GatheredTile {
                let tile = contramap::<ExchangedTile, { Transport::Pdma }, (), _>(device, owned);
                // SAFETY: `Source` and `ChipAxis` name the same four chips.
                unsafe { tile.reshape() }
            };
            // Row tile `tile` of the projection and of the block's input, in the slices of a row's
            // statistics, with the modulation that closes it.
            let stage = |device: &mut Device,
                         out: &Parts,
                         tile: usize|
             -> (Rows, Rows, (RowsParam, RowsParam, RowsParam)) {
                let at = tile.min(*video_tile);
                let gate = contramap::<RowsParam, { Transport::Tdma }, (), _>(
                    device,
                    modulation(mods, at, 2),
                );
                let shift = contramap::<RowsParam, { Transport::Tdma }, (), _>(
                    device,
                    modulation(mods, at, 3),
                );
                let scale = contramap::<RowsParam, { Transport::Tdma }, (), _>(
                    device,
                    modulation(mods, at, 4),
                );
                let base = contramap::<Rows, { Transport::Tdma }, (), _>(device, (input, tile));
                let out = contramap::<Rows, { Transport::Tdma }, (), _>(device, out);
                (out, base, (gate, shift, scale))
            };
            // Closes row tile `tile` of the residual with its projection, and norms it for the
            // feed-forward.
            let close = |device: &mut Device,
                         (out, base, (gate, shift, scale)): (
                Rows,
                Rows,
                (RowsParam, RowsParam, RowsParam),
            ),
                         tile: usize,
                         (residual, normed): (Hidden, Hidden)|
             -> (Hidden, Hidden) {
                let gate = contramap::<ParamRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &gate,
                );
                let sum = zip_with(
                    device,
                    ZipWith::<Rows, GateRuns>::with(|pair, gate: &ParamRegister| {
                        pair.mul(gate, ()).zip_add()
                    }),
                    (out.view(), base.view(), &gate),
                );
                let residual =
                    contramap::<Hidden, { Transport::Tdma }, (), _>(device, (residual, tile, &sum));
                let norm: Rows = {
                    let squares = mean_square(device, &sum);
                    let inverse = map(
                        device,
                        Map::<RowsRoot, (), { Tu::Sub }>::on(|square| square.rsqrt()),
                        squares.view(),
                    );
                    let gain = contramap::<ParamRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &gain,
                    );
                    zip_with(
                        device,
                        ZipWith::<Rows>::on(|x, (inverse, gain)| x.mul(inverse).mul1(gain)),
                        (sum.view(), (&inverse, &gain)),
                    )
                };
                let gain = map(
                    device,
                    Map::<ParamRegister, (), { Tu::Sub }>::on(|scale| scale.add(1.0)),
                    scale.view(),
                );
                let bias = contramap::<ParamRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    shift.view(),
                );
                let norm = zip_with(
                    device,
                    ZipWith::<Rows>::on(|row, (gain, bias)| row.mul(gain).add(bias)),
                    (norm.view(), (&gain, &bias)),
                );
                let normed =
                    contramap::<Hidden, { Transport::Tdma }, (), _>(device, (normed, tile, &norm));
                (residual, normed)
            };

            let owned = own(device, 0);
            let first = exchange(device, &owned);
            let owned = own(device, 1);
            let mut odd_window = exchange(device, &owned);
            let mut even_owned = own(device, 2);
            let mut act: OutRows =
                contramap::<OutRowsCopies, { Transport::Tdma }, (), _>(device, &first).relabel();
            let mut register = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                act.view().tile::<m![Row / 8], 1, OutHalf>(0),
            );
            for pair in 0..row_tiles / 2 {
                let (even, odd) = (2 * pair, 2 * pair + 1);
                let mut out = alloc::<Parts>();
                project::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    &register,
                    &weight,
                    out.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0),
                );
                let even_window = exchange(device, &even_owned);
                let odd_owned = own(device, odd + 2);
                let odd_act: OutRows =
                    contramap::<OutRowsCopies, { Transport::Tdma }, (), _>(device, &odd_window)
                        .relabel();
                let second = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    act.view().tile::<m![Row / 8], 1, OutHalf>(1),
                );
                project::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    &second,
                    &weight,
                    out.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1),
                );
                let third = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    odd_act.view().tile::<m![Row / 8], 1, OutHalf>(0),
                );

                let mut odd_out = alloc::<Parts>();
                project::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    &third,
                    &weight,
                    odd_out.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0),
                );
                // The transfers complete in order, so the closing tile's come before the next
                // rows'.
                let staged = stage(device, &out, even);
                odd_window = exchange(device, &odd_owned);
                even_owned = own(device, even + 4);
                act = contramap::<OutRowsCopies, { Transport::Tdma }, (), _>(device, &even_window)
                    .relabel();
                let fourth = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    odd_act.view().tile::<m![Row / 8], 1, OutHalf>(1),
                );
                (residual, normed) = close(device, staged, even, (residual, normed));
                project::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    &fourth,
                    &weight,
                    odd_out.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1),
                );
                register = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    act.view().tile::<m![Row / 8], 1, OutHalf>(0),
                );
                let staged = stage(device, &odd_out, odd);
                (residual, normed) = close(device, staged, odd, (residual, normed));
            }
            // Of an even number of tiles the last is not alone in its trip, and the weight follows.
            let mut gate_weight = alloc::<UpPanel>();
            for _ in 0..row_tiles % 2 {
                let mut out = alloc::<Parts>();
                project::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    &register,
                    &weight,
                    out.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0),
                );
                let second = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    act.view().tile::<m![Row / 8], 1, OutHalf>(1),
                );
                // No more rows come, so the gates' weight has room beside this one.
                gate_weight = gate_panel(device, weights, 0);
                project::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    &second,
                    &weight,
                    out.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1),
                );
                let staged = stage(device, &out, row_tiles - 1);
                (residual, normed) = close(device, staged, row_tiles - 1, (residual, normed));
            }
            for _ in 0..(row_tiles + 1) % 2 {
                gate_weight = gate_panel(device, weights, 0);
            }
            (residual, normed, gate_weight)
        });

        // # Gated feed-forward: `down(silu(gate(x)) * up(x))`
        device.scope("feed_forward", |device| {
            // `silu(gate) * up`, half of the rows at a time: registers hold no more of `up`.
            let swiglu = |device: &mut Device, gate: &InterRows, up: &InterRows| -> InterRows {
                let mut gated = alloc::<InterRows>();
                #[unroll]
                for half in 0..2 {
                    let up = up.view().tile::<m![Row / 8], 1, InterHalfRow>(half);
                    let up = contramap::<InterRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, up);
                    let into = gated.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(half);
                    zip_with(device, ZipWith::<InterHalfRows>::on(|gate, up| gate.stash().sigmoid().mul(Stash).mul1(up)), (
                            gate.view().tile::<m![Row / 8], 1, InterHalfRow>(half),
                            &up,
                            into,
                        ));
                }
                gated
            };
            let (mut residual, mut gate_weight) = (residual, gate_weight);
            // Half of the intermediate features at a time.
            #[unroll]
            for half in 0..2 {
                // # `silu(gate(x)) * up(x)` of every row band. A register fills under the
                // projections of the one
                // before it, and the next tile starts before `Sub` gates this one.
                let inter = {
                    let bands = row_tiles * const { GroupTile::SIZE / Band::SIZE };
                    let mut inter = alloc::<Intermediate>();
                    // The first gates need the first rows and one weight, so the other weight loads
                    // under them.
                    let mut act: UpRows = contramap::<UpRowsCopies, { Transport::Tdma }, (), _>(device, (&normed, 0)).relabel();
                    let mut first = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, UpHalf>(0));
                    let gate_w = &gate_weight;
                    let up_w = &contramap::<UpPanel, { Transport::Tdma }, (), _>(device, &weights.up_proj[half]);
                    for pair in 0..bands / 2 {
                        let (even, odd) = (2 * pair, 2 * pair + 1);
                        let (mut gate, mut up) = (alloc::<InterRows>(), alloc::<InterRows>());
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &first, gate_w, gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        let odd_act: UpRows = contramap::<UpRowsCopies, { Transport::Tdma }, (), _>(device, (&normed, odd)).relabel();
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &first, up_w, up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        let second = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, UpHalf>(1));
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &second, gate_w, gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));
                        let third = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, odd_act.view().tile::<m![Row / 8], 1, UpHalf>(0));
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &second, up_w, up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));

                        let (mut odd_gate, mut odd_up) = (alloc::<InterRows>(), alloc::<InterRows>());
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &third, gate_w, odd_gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        act = contramap::<UpRowsCopies, { Transport::Tdma }, (), _>(device, (&normed, odd + 1)).relabel();
                        let gated = swiglu(device, &gate, &up);
                        inter = contramap::<Intermediate, { Transport::Tdma }, (), _>(device, (inter, even, &gated));
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &third, up_w, odd_up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        let fourth = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, odd_act.view().tile::<m![Row / 8], 1, UpHalf>(1));
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &fourth, gate_w, odd_gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));
                        first = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, UpHalf>(0));
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &fourth, up_w, odd_up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));
                        let gated = swiglu(device, &odd_gate, &odd_up);
                        inter = contramap::<Intermediate, { Transport::Tdma }, (), _>(device, (inter, odd, &gated));
                    }
                    for _ in 0..bands % 2 {
                        let (mut gate, mut up) = (alloc::<InterRows>(), alloc::<InterRows>());
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &first, gate_w, gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &first, up_w, up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        let second = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, UpHalf>(1));
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &second, gate_w, gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));
                        project::<112, _, _, _, _, _, _, _, _, _, _>(device, &second, up_w, up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));
                        let gated = swiglu(device, &gate, &up);
                        inter = contramap::<Intermediate, { Transport::Tdma }, (), _>(device, (inter, bands - 1, &gated));
                    }
                    inter
                };

                // # `residual + gate * down(inter)` of every row tile, staged as the bands are.
                let weight = contramap::<DownPanelCopies, { Transport::Tdma }, (), _>(device, &weights.down_proj[half]);
                let weight: DownPanel = weight.relabel();
                let load =
                    |device: &mut Device, residual: &Hidden, tile: usize| -> (Parts, PartsParam) {
                        let at = tile.min(*video_tile);
                        let gate = contramap::<PartsParam, { Transport::Tdma }, (), _>(device, modulation(mods, at, 5));
                        let base = contramap::<Parts, { Transport::Tdma }, (), _>(device, (residual, tile));
                        (base, gate)
                    };
                let close = |device: &mut Device,
                             down: &Parts,
                             (base, gate): &(Parts, PartsParam),
                             residual: Hidden,
                             tile: usize|
                 -> Hidden {
                    let gate =
                        contramap::<PartsParamRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, gate);
                    let sum = zip_with(device, ZipWith::<Parts, GateRuns>::with(|pair, gate: &PartsParamRegister| {
                        pair.mul(gate, ()).zip_add()
                    }), (down.view(), base.view(), &gate));
                    contramap::<Hidden, { Transport::Tdma }, (), _>(device, (residual, tile, &sum))
                };
                let mut act: DownRows = contramap::<DownRowsCopies, { Transport::Tdma }, (), _>(device, (&inter, 0)).relabel();
                let mut first = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, DownHalf>(0));
                for pair in 0..row_tiles / 2 {
                    let (even, odd) = (2 * pair, 2 * pair + 1);
                    let mut down = alloc::<Parts>();
                    project::<168, _, _, _, _, _, _, _, _, _, _>(device, &first, &weight, down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0));
                    let odd_act: DownRows = contramap::<DownRowsCopies, { Transport::Tdma }, (), _>(device, (&inter, odd)).relabel();
                    let second = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, DownHalf>(1));
                    project::<168, _, _, _, _, _, _, _, _, _, _>(device, &second, &weight, down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1));
                    let base = load(device, &residual, even);
                    let third = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, odd_act.view().tile::<m![Row / 8], 1, DownHalf>(0));

                    let mut odd_down = alloc::<Parts>();
                    project::<168, _, _, _, _, _, _, _, _, _, _>(device, &third, &weight, odd_down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0));
                    act = contramap::<DownRowsCopies, { Transport::Tdma }, (), _>(device, (&inter, odd + 1)).relabel();
                    let fourth = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, odd_act.view().tile::<m![Row / 8], 1, DownHalf>(1));
                    residual = close(device, &down, &base, residual, even);
                    project::<168, _, _, _, _, _, _, _, _, _, _>(device, &fourth, &weight, odd_down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1));
                    let base = load(device, &residual, odd);
                    first = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, DownHalf>(0));
                    residual = close(device, &odd_down, &base, residual, odd);
                }
                let mut next = alloc::<UpPanel>();
                for _ in 0..row_tiles % 2 {
                    let tile = row_tiles - 1;
                    let mut down = alloc::<Parts>();
                    project::<168, _, _, _, _, _, _, _, _, _, _>(device, &first, &weight, down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0));
                    let second = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, DownHalf>(1));
                    if half == 0 {
                        next = gate_panel(device, weights, 1);
                    }
                    project::<168, _, _, _, _, _, _, _, _, _, _>(device, &second, &weight, down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1));
                    let base = load(device, &residual, tile);
                    residual = close(device, &down, &base, residual, tile);
                }
                if half == 0 {
                    for _ in 0..(row_tiles + 1) % 2 {
                        next = gate_panel(device, weights, 1);
                    }
                    gate_weight = next;
                }
            }
            residual
        })
    }
}

impl Module<(&Request, &Packed, &EmbeddedTime)> for Enter {
    type Output = (Hidden, TimeTable);

    const TOPOLOGY: Topology = TOPOLOGY;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (request, input, time): (&Request, &Packed, &EmbeddedTime),
    ) -> (Hidden, TimeTable) {
        let row_tiles = request
            .local_rows
            .extent::<m![LocalCap]>()
            .div_ceil(RowTile::SIZE);

        let time = time
            .view()
            .relabel::<Chip, m![Timestep, { Symbol<embeddings::Time> }]>();
        let active = Silu.forward(device, time);
        let mut table = alloc::<TimeTable>();
        contramap::<_, { Transport::Tdma }, (), _>(device, (request.time.view(), table.view_mut()));
        #[unroll]
        for row in 0..ModRows::SIZE {
            // SAFETY: the features are the first 28 runs of 96 of the wider axis, in order.
            let active = unsafe {
                active
                    .view()
                    .reshape::<Chip, m![2], m![1 # 256], m![TimeStep, Time / 96 = 28, Time % 96]>()
            };
            let from = active
                .tile::<m![TimeStep], 1, m![TimeStep = 1 # 2, Time / 96 = 28, Time % 96]>(row / 4);
            let to = table
                .view_mut()
                .tile::<m![ModRows], 1, m![ModRows = 1 #{!} 8, Time]>(row)
                .tile::<m![Time / 96], 28, TimeRowMut>(0);
            contramap::<_, { Transport::Tdma }, (), _>(device, (from, to));
        }
        let mut hidden = alloc::<Hidden>();
        for tile in 0..row_tiles {
            let rows = contramap::<Rows, { Transport::Tdma }, (), _>(device, input
                    .view().relabel::<Chip, m![PackedCap / 256, GroupTile, Row, Width]>()
            .tile::<m![PackedCap / 256], 1, m![PackedCap / 256 = 1 # 41, GroupTile, Row, Width]>(
                tile,
            ));
            hidden = contramap::<Hidden, { Transport::Tdma }, (), _>(device, (hidden, tile, &rows));
        }
        (hidden, table)
    }
}

impl Module<(&Request, &Hidden)> for Leave {
    type Output = Packed;

    const TOPOLOGY: Topology = TOPOLOGY;

    #[inline]
    fn forward(&self, device: &mut Device, (request, input): (&Request, &Hidden)) -> Packed {
        let row_tiles = request
            .local_rows
            .extent::<m![LocalCap]>()
            .div_ceil(RowTile::SIZE);

        let mut packed = alloc::<Packed>();
        for tile in 0..row_tiles {
            let rows = contramap::<Rows, { Transport::Tdma }, (), _>(device, (input, tile));
            let to = packed
                .view_mut()
                .relabel::<Chip, m![PackedCap / 256, GroupTile, Row, Width]>()
                .tile::<m![PackedCap / 256], 1, PackedTileMut>(tile);
            contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), to));
        }
        packed
    }
}

/// The outputs a slice keeps, eight a packet, once the input groups' partials are summed.
type Whole<Out, const KEPT: usize> = m![{ Out } % ({ Broadcast<KEPT> }) / 8, { Out } % 8];

/// The packets of a projection. The outputs stay one digit until the reduction splits off the kept
/// ones.
type Loops<Lane, Groups, In, Chunk, Out, const KEPT: usize> = Nest<
    Packets<
        m![
            ({ Out } / 8, In % ({ Chunk }) / 4),
            { Out } % 8 / ({ Out } % 8 / 2)
        ],
        m![{ Out } % 8 % ({ Out } % 8 / 2), In % 4],
        m![{ Out } % 8 % ({ Out } % 8 / 2), In % 4],
        m![{ Out } / 8, In % ({ Chunk }) / 4],
        m![{ Out } % 8, In % 4],
    >,
    Packets<m![{ Out } / 8, In % ({ Chunk }) / 4, { Groups }], m![{ Out } % 8, In % 4]>,
    Packets<m![{ Out } / 8, { Groups }], m![{ Out } % 8]>,
    Packets<
        m![
            { Out } / ({ Broadcast<KEPT> }),
            { Out } % ({ Broadcast<KEPT> }) / 8,
            { Groups },
            { Out } % 8
        ],
        Lane,
        Turned<m![{ Out } % ({ Broadcast<KEPT> }) / 4, { Lane }], m![{ Out } % 4]>,
    >,
>;

/// The weight of half `half` of the feed-forward's gates.
fn gate_panel(device: &mut Device, weights: &BlockWeights, half: usize) -> UpPanel {
    contramap::<UpPanel, { Transport::Tdma }, (), _>(device, &weights.gate_proj[half])
}

/// Each row's mean of squares and the epsilon, in every slice that holds a part of its features.
fn mean_square(device: &mut Device, rows: &Rows) -> RowsMean {
    type Slices = m![GroupTile % 8, Width / 168];
    type Reduced = <Slices as SliceReduce<Width, Broadcast<168>>>::Reduced;
    let mean: Dm<TileCluster, Reduced, m![Row], f32> = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            Dm<TileCluster, Reduced, m![Row], f32>,
            Along<
                Width,
                Packets<m![Row, Width % 168 / 8], m![Width % 168 % 8]>,
                m![Row],
                Turned<m![Row / 2], m![Row % 2]>,
                true,
            >,
        >::on(
            |x| x.fours().square(),
            |sum| {
                sum.div(const { Width::SIZE as f32 })
                    .pad()
                    .plus(const { EPSILON / 32.0 })
            },
        ),
        rows.view(),
    );
    mean.relabel()
}

/// The part of `source`, `[L, A, N, B, R]` in any grouping of its axes, at place `a` of axis `A`
/// and place `b` of axis `B`.
fn at<
    'a,
    L: M,
    A: M + 'static,
    N: M,
    B: M + 'static,
    R: M,
    D: MaterializableScalar,
    X: M,
    Source: M,
>(
    source: HbmTensorView<'a, D, X, Source>,
    (a, b): (usize, usize),
) -> HbmTensorView<'a, D, X, Place<L, A, N, B, R>> {
    source
        .tile::<A, 1, m![{ L }, { A } = 1 # ({ Symbol<SizeOf<A>> }), { N }, { B }, { R }]>(a)
        .tile::<B, 1, Place<L, A, N, B, R>>(b)
}

/// As [`at`], to write.
fn at_mut<
    'a,
    L: M,
    A: M + 'static,
    N: M,
    B: M + 'static,
    R: M,
    D: MaterializableScalar,
    X: M,
    Into: M,
>(
    into: HbmTensorViewMut<'a, D, X, Into>,
    (a, b): (usize, usize),
) -> HbmTensorViewMut<'a, D, X, PlaceMut<L, A, N, B, R>> {
    into.tile::<A, 1, m![{ L }, { A } = 1 #{!} ({ Symbol<SizeOf<A>> }), { N }, { B }, { R }]>(a)
        .tile::<B, 1, PlaceMut<L, A, N, B, R>>(b)
}

/// Modulation chunk `chunk` of every row group of tile `tile`.
fn modulation(
    chunks: &ModulationTiles,
    tile: usize,
    chunk: usize,
) -> HbmTensorView<
    '_,
    bf16,
    Chip,
    Place<m![1], m![SpanTile], m![1], m![ModChunks], m![GroupTile, Width]>,
> {
    at(chunks.view(), (tile, chunk))
}

/// Row tile `tile` of `rows`.
fn group_tile<Groups: AxisName>(
    rows: &RowGroups<Groups>,
    tile: usize,
) -> HbmTensorView<
    '_,
    bf16,
    Chip,
    m![Groups / GroupTile = 1 # (Groups / GroupTile), GroupTile, Width / 168, Row, Width % 168],
> {
    rows.view()
        .relabel::<Chip, m![Groups / GroupTile, GroupTile, Width / 168, Row, Width % 168]>()
        .tile::<m![Groups / GroupTile], 1, _>(tile)
}

/// Row tile `tile` of keys or values, `[Lead, KeyGroups, Rest]`, to write.
fn key_tile_mut<Lead: AxisName, Rest: M>(
    heads: &mut Dram<m![Lead, KeyGroups, { Rest }]>,
    tile: usize,
) -> HbmTensorViewMut<
    '_,
    bf16,
    Chip,
    m![Lead, KeyGroups / GroupTile = 1 #{!} (KeyGroups / GroupTile), GroupTile, { Rest }],
> {
    heads
        .view_mut()
        .relabel::<Chip, m![Lead, KeyGroups / GroupTile, GroupTile, { Rest }]>()
        .tile::<m![KeyGroups / GroupTile], 1, _>(tile)
}

/// Projects a register of rows into `KEPT` outputs a slice of the destination for each of its eight
/// rows: the slices of the input parts sum their FP32 partials, and each output rounds once.
#[inline]
fn project<
    'a,
    const KEPT: usize,
    X: M,
    C: M,
    S: M,
    DstS: M,
    E: M,
    Lane: M,
    Groups: M,
    In: AxisName,
    Chunk: Count,
    Out: M,
>(
    device: &mut Device,
    register: &'a RowRegister<X, C, S, Lane, Groups, In, Chunk>,
    weight: &'a DmTensor<bf16, X, C, S, Pair<Out, Modulo<Symbol<In>, Chunk>>>,
    into: DmTensorViewMut<'a, bf16, X, C, DstS, E>,
) {
    const {
        assert!(
            Lane::SIZE == 8 && KEPT.is_multiple_of(8) && Out::SIZE.is_multiple_of(KEPT),
            "a slice keeps whole packets of eight outputs for eight rows"
        );
        assert!(
            Lane::SIZE * Groups::SIZE * Chunk::SIZE * 2 <= 32 * 1024,
            "a row register fills at most one of the two register banks"
        );
    }
    contract(
        device,
        Contract::<
            DmTensor<bf16, X, C, DstS, m![1]>,
            { Transport::Direct(Tu::Main) },
            Loops<Lane, Groups, In, Chunk, Out, KEPT>,
        >::then(LaneMode::Interleaved, |x| {
            x.reduce_slices::<{ ReduceOp::Sum }, _, Whole<Out, KEPT>>()
        }),
        (weight.view(), register, into),
    );
}
