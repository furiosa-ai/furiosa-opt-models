//! The denoiser's joint blocks as one flat program, with exact softmax attention.
//!
//! - The clusters split a tile's rows and share every weight. A register of 64 rows meets each
//!   weight, and the slices of 32 input parts sum their partials.
//! - `refiner`, `split` and `head` run the stages around the blocks, `rows` the copies between a
//!   request's rows and the joined ones. `tile` and `span` are the projection and the attention that
//!   they share with the text encoder and the video decoder.

use super::block::*;
use super::{Denoiser, Timestep};
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::{AllGather, Columns, Fill, SwitchConfig};
use crate::primitives::hardware::ve::{Packets, Routed, Turned};
use crate::primitives::order::Lanes as _;
use crate::primitives::reduce::{Along, SliceReduce, Slices};
use crate::primitives::stage::Stash;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Contract, Map, Reduce, Transport, ZipWith, contract, contramap, map, reduce, zip_with,
};
use crate::tensor::layout::SizeOf;
use crate::tensor::prelude::*;
use crate::tensor::{alloc, memory};
use crate::{Module, Scheduled};
use std::marker::PhantomData;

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
            .relabel::<Chip, m![Timestep, { Symbol<super::Time> }]>();
        let active = activate(device, time);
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

// # Attention of a query tile and a key span

const NEG_LARGE: f32 = -1.0e30;

/// The largest score of each query row, whose keys lie over several slices. A packet goes to the next
/// owner of the rows each, so none waits for the float stage of another.
type RowPeaks = Slices<
    Packets<m![QueryRow, KeyBlock / 8, QueryShare], m![KeyBlock % 8]>,
    Along<
        KeyBlock,
        Packets<m![QueryRow, KeyBlock / 8], m![KeyBlock % 8]>,
        m![QueryRow],
        Turned<m![QueryRow / 2], m![QueryRow % 2]>,
    >,
>;
type Stream = m![QueryRow / 2, KeyBlock / 16, QueryShare, Head / 16];
type Added = m![QueryRow / 2, KeyBlock / 16, QueryShare, KeyBlock % 16 / 8];
/// A score of every row of a query tile, held by rows, and every key of a span, in registers.
type Scoring = Nest<
    Routed<
        Stream,
        Packets<
            m![{ Stream }, QueryRow % 2],
            m![Head % 16],
            m![Head % 16],
            m![QueryRow / 2, KeyBlock / 16, Head / 16],
            m![QueryRow % 2, Head % 16],
        >,
    >,
    Packets<m![{ Stream }, KeyBlock % 16 / 8], m![QueryRow % 2, Head % 16]>,
    Packets<Added, m![QueryRow % 2]>,
    Packets<m![{ Added }, QueryRow % 2], m![KeyBlock % 8]>,
>;

/// The weights of a span, and the keys and the values of the next one.
type Weighed = (Weights, KeyRows, (ValueSquares, Values));
/// What a span leaves to the next: its scores, and the registers of its keys and values.
type State = (Weighed, KeyRegister, ValueRegister);

/// Query tiles of `Slots` head slots and the key spans they attend. `Copies` query slice groups
/// share a head slot.
///
/// - [`Tiles::attend_bounded`] takes `exp(score)` itself for a weight. Softmax does not see a factor
///   that a whole row shares, so this is exact where the head gains
///   [bound the scores](bounds_scores). The exponential needs no more than its own scores, and takes
///   them on their way out of the contraction.
/// - [`Tiles::attend_online`] holds for any score: it divides the weights of a row by the
///   exponential of its rising maximum, which each span waits for.
struct Tiles<'a, Slots, Copies> {
    heads: &'a HeadStore,
    visible: &'a Visible,
    /// Key spans, an odd number.
    spans: usize,
    /// The row tile of the first query tile, and the number of query tiles.
    first: usize,
    count: usize,
    slots: PhantomData<fn() -> (Slots, Copies)>,
}

impl<Slots: AxisName, Copies: M> Tiles<'_, Slots, Copies> {
    /// Slot group and row tile of a query tile: tiles of the same query rows follow each other.
    fn place(&self, tile: usize) -> (usize, usize) {
        let groups = const { ClusterHeads::SIZE.div_ceil(Slots::SIZE) };
        (tile % groups, self.first + tile / groups)
    }

    fn queries(&self, device: &mut Device, tile: usize) -> QueryRows {
        let (query, ..) = self.heads;
        let rows = at::<
            m![{ HeadCluster }],
            m![HeadPad % 8 / ({ Symbol<Slots> })],
            m![HeadPad % ({ Symbol<Slots> })],
            m![JoinedGroups / ({ Symbol<TileGroups<Slots>> })],
            m![JoinedGroups % ({ Symbol<TileGroups<Slots>> }), Row, Head],
            _,
            _,
            _,
        >(query.view(), self.place(tile));
        let tile = contramap::<TileHeads<Slots>, { Transport::Tdma }, (), _>(device, rows);
        tile.relabel()
    }

    /// Key span `k` of the heads of `tile`, a copy for each query slice group.
    fn keys(&self, device: &mut Device, (tile, k): (usize, usize)) -> KeyRows {
        let (_, key, _) = self.heads;
        let span = at::<
            m![{ HeadCluster }],
            m![HeadPad % 8 / ({ Symbol<Slots> })],
            m![HeadPad % ({ Symbol<Slots> })],
            m![KeyGroups / 160],
            m![KeyGroups % 160, Row, Head],
            _,
            _,
            _,
        >(key.view(), (self.place(tile).0, k % KeySpans::SIZE));
        let span = contramap::<SpanHeads<Slots, Copies>, { Transport::Tdma }, (), _>(device, span);
        span.relabel()
    }

    /// Value span `k` of the heads of `tile`, and its channels' place above eight copies of its
    /// visibility.
    fn values(&self, device: &mut Device, (tile, k): (usize, usize)) -> (ValueSquares, Values) {
        let (.., value) = self.heads;
        let span = at::<
            m![ValueHalf],
            m![KeyGroups / 160],
            m![KeyGroups % 160, Row / 8],
            m![ValueLanes / 128 / ({ Symbol<Slots> })],
            ValueSquare<Slots>,
            _,
            _,
            _,
        >(value.view(), (k % KeySpans::SIZE, self.place(tile).0));
        let span = contramap::<SpanValues<Slots, Copies>, { Transport::Tdma }, (), _>(device, span);
        let span: ValueSquares = span.relabel();
        let mut staged = alloc::<Values>();
        let ones = staged
            .view_mut()
            .tile::<m![Channel], 8, OnesPlace>(Head::SIZE);
        // SAFETY: trailing 8 channels hold one visibility copy per query slice group.
        let ones = unsafe { ones.reshape::<Chip, EachCluster, m![8, KeyShare], OnesValues>() };
        let from = self.visible.view().tile::<m![KeySpans], 1, VisibleSpan>(k);
        contramap::<_, { Transport::Tdma }, (), _>(device, (from, ones));
        (span, staged)
    }

    /// The channels of a value span, in their place.
    fn turn(device: &mut Device, (span, mut staged): (ValueSquares, Values)) -> Values {
        let head = staged.view_mut().tile::<m![Channel], 128, HeadPlace>(0);
        // SAFETY: leading 128 channels of `Channel = 136` hold the value head.
        let head = unsafe { head.reshape::<Chip, HeadCluster, KeySlices, HeadValues>() };
        contramap::<
            PaddedValues,
            { Transport::Te(Tu::Sub) },
            Columns<bf16, m![1], m![Head], m![KeyBlock]>,
            _,
        >(device, (span.view(), head));
        staged
    }

    /// Stores the means of `tile`.
    fn store(&self, device: &mut Device, tile: usize, sums: &Sums, into: &mut JoinedHeads) {
        let ones = sums
            .view()
            .tile::<m![Channel], 8, m![QueryRow, Channel = 8 # Channel]>(Head::SIZE);
        // SAFETY: trailing 8 channels hold the replicated per-row softmax mass.
        let mass = unsafe { ones.reshape::<Chip, HeadCluster, QuerySlices, MassPlace>() };
        let mass = contramap::<MassRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, mass);
        let values = sums
            .view()
            .tile::<m![Channel], 128, m![QueryRow, Channel = 128 # Channel]>(0);
        // SAFETY: leading 128 channels hold the weighted value sums.
        let values = unsafe { values.reshape::<Chip, HeadCluster, QuerySlices, MeanPlace>() };
        let means = zip_with(
            device,
            ZipWith::<Means>::on(|sum, mass: &Vrf<_, _, _>| sum.div(mass)),
            (values, &mass),
        );
        let means: Dm<HeadCluster, TileSlice<Slots>, m![Row, Head]> = means.relabel();
        // Turned to 32 features by row, a slice's store is one run.
        let means = contramap::<
            Dm<_, _, m![Head / 32, Row, Head % 32]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, means.view());
        // Slot `h` of cluster `c` leaves as attended head `2 * h + c`.
        let (group, rows) = self.place(tile);
        let to = at_mut::<
            m![1],
            m![JoinedGroups / ({ Symbol<TileGroups<Slots>> })],
            m![JoinedGroups % ({ Symbol<TileGroups<Slots>> })],
            m![HeadSlot / ({ Symbol<Slots> })],
            AttendedHeads<Slots>,
            _,
            _,
            _,
        >(into.view_mut(), (rows, group));
        contramap::<_, { Transport::Tdma }, (), _>(device, (means.view(), to));
    }

    /// Attends every tile, for a block whose head gains bound its scores.
    fn attend_bounded(&self, device: &mut Device, mut attended: JoinedHeads) -> JoinedHeads {
        // The weights of a span for `queries`, from its keys in registers. The keys and values of
        // span `next` load beside them.
        let score = |device: &mut Device,
                     queries: &QueryRows,
                     key: &KeyRegister,
                     next: (usize, usize)|
         -> Weighed {
            let route = SwitchConfig::Broadcast01 {
                slice1: KeyShare::SIZE,
                slice0: 1,
                time0: const { Head::SIZE / 16 },
            };
            let weights = contract(
                device,
                Contract::<Weights, { Transport::Switch(Tu::Main) }, Scoring>::then(
                    LaneMode::Interleaved,
                    |score| score.plain().fp(|x| x.mul(SCALE).exp()),
                ),
                ((queries.view(), route), key, ()),
            );
            let values = self.values(device, next);
            let keys = self.keys(device, next);
            (weights, keys, values)
        };
        // Adds a span to the `sums` of its tile, or starts them, and fills the registers of the
        // next one. A fill waits for the contraction that reads its bank.
        let weigh = |device: &mut Device,
                     sums: Option<&Sums>,
                     (weights, keys, values): Weighed,
                     value: &ValueRegister|
         -> (Sums, KeyRegister, ValueRegister) {
            let span = contract(
                device,
                Contract::<Sums, { Transport::Direct(Tu::Main) }>::new(),
                (&weights, value),
            );
            let key = hold_keys(device, &keys);
            let values = Self::turn(device, values);
            let value = hold_values(device, &values);
            let sums = match sums {
                Some(sums) => zip_with(
                    device,
                    ZipWith::<Sums, SumRuns>::on(|pair| pair.zip_add()),
                    (sums.view(), span.view()),
                ),
                None => span,
            };
            (sums, key, value)
        };
        // A trip starts at a weighing: a wait at its start is for all that `Sub` was given, and the
        // score before it outlasts the fills. The state holds the keys' register, which nothing
        // reads, so that each register keeps its bank.
        let step = |device: &mut Device,
                    sums: Option<&Sums>,
                    queries: &QueryRows,
                    (scores, _, value): State,
                    next: (usize, usize)|
         -> (Sums, State) {
            let (sums, key, value) = weigh(device, sums, scores, &value);
            let scores = score(device, queries, &key, next);
            (sums, (scores, key, value))
        };
        let mut queries = self.queries(device, 0);
        // The sums of a tile's first span and the scores of its second. The end of a tile starts
        // the next, so a loop over spans takes the state of the loop over tiles as it comes.
        let (mut sums, mut state) = {
            let values = self.values(device, (0, 0));
            let keys = self.keys(device, (0, 0));
            let key = hold_keys(device, &keys);
            let values = Self::turn(device, values);
            let value = hold_values(device, &values);
            let scores = score(device, &queries, &key, (0, 1));
            step(device, None, &queries, (scores, key, value), (0, 2))
        };
        for tile in 0..self.count {
            for pair in 0..self.spans / 2 - 1 {
                let k = 2 * pair + 1;
                let half;
                (half, state) = step(device, Some(&sums), &queries, state, (tile, k + 2));
                (sums, state) = step(device, Some(&half), &queries, state, (tile, k + 3));
            }
            // The last tile starts itself again, and nothing reads that span.
            let after = (tile + 1).min(self.count - 1);
            let (half, (scores, _, value)) = step(device, Some(&sums), &queries, state, (after, 0));
            queries = self.queries(device, after);
            let (ended, key, value) = weigh(device, Some(&half), scores, &value);
            self.store(device, tile, &ended, &mut attended);
            let scores = score(device, &queries, &key, (after, 1));
            (sums, state) = step(device, None, &queries, (scores, key, value), (after, 2));
        }
        attended
    }

    /// Attends every tile, whatever its scores, as an online softmax: a row's weights and sums
    /// follow its rising maximum.
    fn attend_online(&self, device: &mut Device, mut attended: JoinedHeads) -> JoinedHeads {
        // The row maximum of no rows.
        let floor = contramap::<Peaks, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            Fill::<{ NEG_LARGE.to_bits() }>,
        );
        // Decays the sums before the scored span, weighs the scored one and scores the next. The
        // weights outlast the score, so what they read is copied first, beside the decay.
        let advance = |device: &mut Device,
                       queries: &QueryRows,
                       scored: &Scored,
                       weights: &mut Weights|
         -> (Peaks, Scores) {
            let spread = contramap::<PeakCopies, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scored.peak,
            );
            let spread: PeakSpread = spread.relabel();
            let factor = zip_with(
                device,
                ZipWith::<Peaks>::on(|peak, previous: &PeakRegister| peak.sub(previous).neg_exp()),
                (scored.peak.view(), &scored.previous),
            );
            zip_with(
                device,
                ZipWith::<Weights, (), { Tu::Sub }>::on(|score, peak: &PeakSpread| {
                    score.mul_add(-SCALE, peak).neg_exp()
                }),
                (scored.scores.view(), &spread, weights.view_mut()),
            );
            let scores = contract(
                device,
                Contract::<Scores, { Transport::Switch(Tu::Main) }>::new(),
                (queries, &scored.key),
            );
            (factor, scores)
        };
        // Adds the scored span to its tile's sums. Beside its weights on `Sub`, `Main`
        // scores the next span for `queries`. That one takes its values from `next_values`,
        // and the one after it its keys from `next_key`. It rises from `peak`: after the
        // last span of a tile that is the maximum of no rows, whose decay clears the sums.
        let span = |device: &mut Device,
                    next_key: (usize, usize),
                    next_values: (usize, usize),
                    queries: &QueryRows,
                    scored: &Scored,
                    peak: &Peaks|
         -> Scored {
            // Placed before the loads, which would leave no room for it in one piece.
            let mut weights = alloc::<Weights>();
            // A load waits for all that `Main` was given before it: here the row maximum,
            // not a score.
            let next_key = self.keys(device, next_key);
            let next = self.values(device, next_values);
            let (factor, scores) = advance(device, queries, scored, &mut weights);
            let product = contract(
                device,
                Contract::<Sums, { Transport::Direct(Tu::Main) }>::new(),
                (&weights, &scored.values),
            );
            let previous =
                contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, peak);
            let factor =
                contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, &factor);
            let key = hold_keys(device, &next_key);
            let values = Self::turn(device, next);
            let sums = zip_with(
                device,
                ZipWith::<Sums, SumRuns>::with(|pair, factor: &PeakRegister| {
                    pair.mul(factor, ()).zip_add()
                }),
                (scored.sums.view(), product.view(), &factor),
            );
            let peak = reduce(
                device,
                Reduce::<{ ReduceOp::Max }, Peaks, RowPeaks>::on(
                    |score| score.fours().mul(SCALE),
                    |peak| peak.pad().max(&previous),
                ),
                scores.view(),
            );
            // The contraction no longer reads its bank.
            let values = hold_values(device, &values);
            Scored {
                scores,
                values,
                previous,
                peak,
                sums,
                key,
            }
        };
        // A tile's last span is weighed beside the scores of the next tile's first, so
        // `Main` does not wait between two tiles. Every step reads one score buffer and
        // writes the other, so a loop trip takes two steps: it returns its state to the
        // buffers it came in, which it cannot reuse in between.
        let once = self.count.min(1);
        // The last tile starts itself again, and nothing reads those scores.
        let next = |tile: usize| (tile + 1).min(self.count - 1);
        let mut tile_queries = self.queries(device, 0);
        // The first span of tile 0.
        let mut scored = {
            let key = self.keys(device, (0, 0));
            let key = hold_keys(device, &key);
            let scores = contract(
                device,
                Contract::<Scores, { Transport::Switch(Tu::Main) }>::new(),
                (&tile_queries, &key),
            );
            let next_key = self.keys(device, (0, 1));
            let next = self.values(device, (0, 0));
            let previous =
                contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, &floor);
            let sums = contramap::<Sums, { Transport::Direct(Tu::Sub) }, (), _>(device, Fill::<0>);
            let peak = reduce(
                device,
                Reduce::<{ ReduceOp::Max }, Peaks, RowPeaks>::on(
                    |score| score.fours().mul(SCALE),
                    |peak| peak.pad().max(&previous),
                ),
                scores.view(),
            );
            let key = hold_keys(device, &next_key);
            let values = Self::turn(device, next);
            let values = hold_values(device, &values);
            Scored {
                scores,
                values,
                previous,
                peak,
                sums,
                key,
            }
        };
        for pair in 0..self.count / 2 {
            let (even, odd) = (2 * pair, 2 * pair + 1);
            let odd_queries = self.queries(device, odd);
            for k in 0..self.spans / 2 - 1 {
                let k = 2 * k;
                let key = (even, (k + 3).min(self.spans - 1));
                let before = span(
                    device,
                    (even, k + 2),
                    (even, k + 1),
                    &tile_queries,
                    &scored,
                    &scored.peak,
                );
                scored = span(
                    device,
                    key,
                    (even, k + 2),
                    &tile_queries,
                    &before,
                    &before.peak,
                );
            }
            // The two spans before the last, after which come the keys of the next tile.
            for _ in 0..once {
                let (key, values) = ((even, self.spans - 1), (even, self.spans - 2));
                let before = span(device, key, values, &tile_queries, &scored, &scored.peak);
                scored = span(
                    device,
                    (odd, 0),
                    (even, self.spans - 1),
                    &tile_queries,
                    &before,
                    &before.peak,
                );
            }
            for _ in 0..once {
                let ended = span(device, (odd, 1), (odd, 0), &odd_queries, &scored, &floor);
                self.store(device, even, &ended.sums, &mut attended);
                scored = span(
                    device,
                    (odd, 2),
                    (odd, 1),
                    &odd_queries,
                    &ended,
                    &ended.peak,
                );
            }
            tile_queries = self.queries(device, next(odd));
            for k in 1..self.spans / 2 {
                let k = 2 * k - 1;
                let key = (odd, (k + 3).min(self.spans - 1));
                let before = span(
                    device,
                    (odd, k + 2),
                    (odd, k + 1),
                    &odd_queries,
                    &scored,
                    &scored.peak,
                );
                scored = span(
                    device,
                    key,
                    (odd, k + 2),
                    &odd_queries,
                    &before,
                    &before.peak,
                );
            }
            for _ in 0..once {
                let (key, values) = ((next(odd), 0), (odd, self.spans - 1));
                let before = span(device, key, values, &odd_queries, &scored, &scored.peak);
                let (key, values) = ((next(odd), 1), (next(odd), 0));
                scored = span(device, key, values, &tile_queries, &before, &floor);
                self.store(device, odd, &scored.sums, &mut attended);
            }
        }
        if self.count % 2 == 1 {
            // Nothing follows this tile, so its last pair may load the last keys for no
            // one.
            let tile = self.count - 1;
            for k in 0..self.spans / 2 {
                let k = 2 * k;
                let key = (tile, (k + 3).min(self.spans - 1));
                let before = span(
                    device,
                    (tile, k + 2),
                    (tile, k + 1),
                    &tile_queries,
                    &scored,
                    &scored.peak,
                );
                scored = span(
                    device,
                    key,
                    (tile, k + 2),
                    &tile_queries,
                    &before,
                    &before.peak,
                );
            }
            let ended = span(device, (tile, 1), (tile, 0), &tile_queries, &scored, &floor);
            self.store(device, tile, &ended.sums, &mut attended);
        }
        attended
    }
}

pub mod split {
    //! Projections whose FP32 sums or operands keep more than BF16 precision.
    //!
    //! - Projections of packed rows whose FP32 offsets join their sums before one rounding.
    //! - Projections of FP32 rows or coefficients as two BF16 parts: each value's rounding (the high
    //!   part) and the rounding of what remains (the low part). The sum over the high parts plus the
    //!   sum over the low parts, then the FP32 offset, recovers an FP32 product to within 2^-17 of
    //!   each term.
    //! - Coefficients stack their parts as output features ([`Stacked`]); rows put theirs side by side
    //!   as input features ([`Sides`]), against coefficients `[high | high]` and `[low | 0]`.

    use crate::Module;
    use crate::functional::normalization::{Chunk, FeatureSlices};
    use crate::modules::linear::Linear;
    use crate::primitives::contract::{LaneMode, Nest};
    use crate::primitives::hardware::ve::{Packets, Turned};
    use crate::primitives::order::Lanes as _;
    use crate::primitives::{
        Contract, Map, Transport, ZipWith, contract, contramap, map, zip_with,
    };
    use crate::tensor::memory::Transfer;
    use crate::tensor::prelude::*;
    use crate::tensor::{Parameter, Weight, alloc, dm, hbm, view};
    use std::borrow::Borrow;
    use std::marker::PhantomData;

    axes![Strip = 64];

    /// The strips of rows `R`.
    #[derive(Clone, Debug)]
    pub struct Strips<R>(PhantomData<R>);

    impl<R: AxisName> AxisName for Strips<R> {
        const NAME: Ident = Ident::new("Strips");
        const SIZE: usize = R::SIZE / Strip::SIZE;
    }

    impl<R: AxisName> Strips<R> {
        /// `strip` as strip `at` of `rows`.
        pub(super) fn store<W: AxisName, X: M>(
            device: &mut Device,
            strip: &Tile<bf16, W, X>,
            rows: &mut Rows<R, W, X>,
            at: usize,
        ) {
            type Target<R, W> =
                m![{ Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }), Strip, W];
            let rows = view::relabel::<HbmTensorViewMut<_, X, Banded<R, W>>, _>(rows.view_mut());
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    strip.view(),
                    view::tile::<m![{ Symbol<Strips<R>> }], 1, Target<R, W>, _>(rows, at),
                ),
            );
        }
    }

    /// BF16 rows in HBM.
    pub(super) type Rows<R, W, X = m![1]> = HbmTensor<bf16, X, m![R, W]>;
    pub(super) type Banded<R, W> = m![{ Symbol<Strips<R>> }, Strip, W];
    pub(super) type Half = m![Strip / 32];
    pub(super) type Slices<W> = m![Strip % 32 / 8, W / 128 # 64];
    pub(super) type Tile<D, W, X> = DmTensor<D, X, Half, Slices<W>, m![Strip % 8, W % 128]>;
    pub(super) type Feature<D, W, X> = DmTensor<D, X, Half, Slices<W>, m![W % 128]>;
    pub(super) type Operand<W, X> = VrfTensor<f32, X, Half, Slices<W>, m![W % 128]>;

    /// Inputs of a part: the most that leave a power of two of them and fit a batch of a strip's rows
    /// in the register file.
    #[derive(Clone, Debug)]
    pub struct Inputs<In>(PhantomData<In>);

    impl<In: AxisName> AxisName for Inputs<In> {
        const NAME: Ident = Ident::new("Inputs");
        const SIZE: usize = {
            let mut parts = 1;
            while In::SIZE / parts > 672 {
                parts *= 2;
            }
            assert!(In::SIZE.is_multiple_of(parts * 32));
            In::SIZE / parts
        };
    }

    /// Outputs of a slice: a cluster's half of `Out` over as many slices as leave it whole groups of
    /// four.
    #[derive(Clone, Debug)]
    pub struct Outputs<In, Out>(PhantomData<(In, Out)>);

    impl<In: AxisName, Out: AxisName> AxisName for Outputs<In, Out> {
        const NAME: Ident = Ident::new("Outputs");
        const SIZE: usize = {
            let mut slices = 256 / (In::SIZE / Inputs::<In>::SIZE);
            while !(Out::SIZE / 2).is_multiple_of(4 * slices) {
                slices /= 2;
            }
            Out::SIZE / 2 / slices
        };
    }

    pub(super) type Share<In> = Symbol<Inputs<In>>;
    pub(super) type Block<In, Out> = Symbol<Outputs<In, Out>>;
    pub(super) type OutputHalf<Out> = m![Out / (Out / 2)];
    type Idle<In, Out> = m![256 / (Out / 2 / ({ Block<In, Out> })) / (In / ({ Share<In> }))];
    /// A cluster's outputs by the parts of the inputs, and the slices once the parts meet.
    pub(super) type Parts<In, Out> = m![
        Out % (Out / 2) / ({ Block<In, Out> }),
        1 # ({ Idle<In, Out> }),
        In / ({ Share<In> })
    ];
    pub(super) type Met<In, Out> = m![
        Out % (Out / 2) / ({ Block<In, Out> }),
        1 # ({ Idle<In, Out> }),
        1 # (In / ({ Share<In> }))
    ];

    /// Two features per output feature: its BF16 high part, then its BF16 low part.
    pub struct Stacked<Out>(PhantomData<Out>);

    impl<Out: AxisName> AxisName for Stacked<Out> {
        const NAME: Ident = Ident::new("Stacked");
        const SIZE: usize = 2 * Out::SIZE;
    }

    /// Two features per input feature: its BF16 high part's, then its low part's.
    pub struct Sides<In>(PhantomData<In>);

    impl<In> Default for Sides<In> {
        fn default() -> Self {
            Self::new()
        }
    }

    impl<In> Sides<In> {
        pub const fn new() -> Self {
            Self(PhantomData)
        }
    }

    impl<In: AxisName> AxisName for Sides<In> {
        const NAME: Ident = Ident::new("Sides");
        const SIZE: usize = 2 * In::SIZE;
    }

    /// BF16 rows projected by `weight` with a per-output FP32 `bias`, each FP32 sum plus its offset
    /// rounded once to BF16; both are held owned or borrowed.
    #[derive(DeviceSend, Transfer)]
    pub struct Biased<
        In: AxisName,
        Out: AxisName,
        X: M = m![1],
        Matrix = Linear<Weight<In, Out, X>>,
        Offset = HbmTensor<f32, X, m![Out]>,
    > {
        #[transfer(flatten)]
        pub weight: Matrix,
        pub bias: Offset,
        pub shape: PhantomData<fn() -> (In, Out, X)>,
    }

    impl<In: AxisName, Out: AxisName, X: M> Biased<In, Out, X> {
        pub fn new(weight: Parameter<m![Out, In], X>, bias: HbmTensor<f32, X, m![Out]>) -> Self {
            Self {
                weight: Linear::new(weight, ()),
                bias,
                shape: PhantomData,
            }
        }
    }

    impl<In: AxisName, Out: AxisName, R: AxisName, X: M, Coefficients, Offset>
        Module<&Rows<R, In, X>>
        for Biased<In, Out, X, Linear<Weight<In, Out, X, Coefficients>>, Offset>
    where
        Coefficients: Borrow<HbmTensor<bf16, X, m![Out, In]>>,
        Offset: Borrow<HbmTensor<f32, X, m![Out]>>,
    {
        type Output = Rows<R, Out, X>;

        fn forward(&self, device: &mut Device, input: &Rows<R, In, X>) -> Self::Output {
            type C<Matrix> = Symbol<Chunk<Matrix>>;
            type Sums<D, Matrix, X> = DmTensor<
                D,
                X,
                Half,
                FeatureSlices<Matrix>,
                m![Strip % 32, Matrix % ({ C<Matrix> })],
            >;
            let sums = sums(device, input, self.weight.weight.tensor());
            let bias: &HbmTensor<f32, X, m![Out]> = self.bias.borrow();
            let bias = contramap::<
                DmTensor<f32, X, Half, FeatureSlices<Out>, m![Out % ({ C<Out> })]>,
                { Transport::Tdma },
                (),
                _,
            >(device, bias.view());
            let bias: VrfTensor<f32, X, Half, FeatureSlices<Out>, m![Out % ({ C<Out> })]> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    bias.view(),
                );
            let sums = sums.view().relabel::<X, Banded<R, Out>>();
            let mut output = hbm();
            for tile in 0..Strips::<R>::SIZE {
                let in_dm = contramap::<Sums<f32, Out, X>, { Transport::Tdma }, (), _>(
                    device,
                    sums.tile::<m![{ Symbol<Strips<R>> }], 1, m![
                        { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }),
                        Strip,
                        Out
                    ]>(tile),
                );
                let rounded: Sums<bf16, Out, X> = zip_with(
                    device,
                    ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, bias| x.plain().plus(bias)),
                    (in_dm.view(), &bias),
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        rounded.view(),
                        output.view_mut().relabel::<X, Banded<R, Out>>().tile::<m![
                            { Symbol<Strips<R>> }
                        ], 1, m![
                            { Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }),
                            Strip,
                            Out
                        ]>(
                            tile
                        ),
                    ),
                );
            }
            output
        }
    }

    axes![Part = 2, Frequency = 128];

    /// FP32 coefficients as stacked BF16 high and low parts, made from the checkpoint's FP32 `weight`,
    /// with FP32 offsets: one contraction makes the FP32 product within 2^-17 of each term.
    #[derive(DeviceSend, Transfer)]
    #[transfer(manual)]
    pub struct Precise<
        In: AxisName,
        Out: AxisName,
        X: M = m![1],
        Matrix = Linear<Weight<In, Stacked<Out>, X>>,
        Offset = HbmTensor<f32, X, m![Out]>,
    > {
        pub weight: Matrix,
        pub bias: Offset,
        pub shape: PhantomData<fn() -> (In, Out, X)>,
    }

    impl<In: AxisName, Out: AxisName, X: M> Precise<In, Out, X> {
        pub fn new(
            parts: Parameter<m![{ Symbol<Stacked<Out>> }, In], X>,
            bias: HbmTensor<f32, X, m![Out]>,
        ) -> Self {
            Self {
                weight: Linear::new(parts, ()),
                bias,
                shape: PhantomData,
            }
        }
    }

    impl<In: AxisName, Out: AxisName, R: AxisName, X: M, Coefficients, Offset>
        Module<&Rows<R, In, X>>
        for Precise<In, Out, X, Linear<Weight<In, Stacked<Out>, X, Coefficients>>, Offset>
    where
        Coefficients: Borrow<HbmTensor<bf16, X, m![{ Symbol<Stacked<Out>> }, In]>>,
        Offset: Borrow<HbmTensor<f32, X, m![Out]>>,
    {
        type Output = HbmTensor<f32, X, m![R, Out]>;

        fn forward(&self, device: &mut Device, input: &Rows<R, In, X>) -> Self::Output {
            // A row a slice: an output this narrow spreads over too few slices to share them.
            type Each = m![Strip % 32 # 256];
            type Sums<Out, X> = DmTensor<f32, X, Half, Each, m![Out]>;
            let sums = sums(device, input, self.weight.weight.tensor());
            let bias: &HbmTensor<f32, X, m![Out]> = self.bias.borrow();
            let bias = contramap::<DmTensor<f32, X, Half, Each, m![Out]>, { Transport::Tdma }, (), _>(
                device,
                bias.view(),
            );
            let bias: VrfTensor<f32, X, Half, Each, m![Out]> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    bias.view(),
                );
            let sums = sums
                .view()
                .relabel::<X, m![{ Symbol<Strips<R>> }, Strip, Part, Out]>();
            let mut output = hbm();
            for tile in 0..Strips::<R>::SIZE {
                let part = |device: &mut Device, part: usize| -> Sums<Out, X> {
                    contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                        device,
                        sums.tile::<m![{ Symbol<Strips<R>> }], 1, m![
                            { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }),
                            Strip,
                            Part,
                            Out
                        ]>(tile)
                            .tile::<m![Part], 1, m![
                                { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }),
                                Strip,
                                Part = 1 # 2,
                                Out
                            ]>(part),
                    )
                };
                let (high, low) = (part(device, 0), part(device, 1));
                let low: VrfTensor<f32, X, Half, Each, m![Out]> =
                    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        low.view(),
                    );
                let sum: Sums<Out, X> = zip_with(
                    device,
                    ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, (low, bias)| {
                        x.plain().fp(|x| x.add(low)).plus(bias)
                    }),
                    (high.view(), (&low, &bias)),
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        sum.view(),
                        output.view_mut().relabel::<X, Banded<R, Out>>().tile::<m![
                            { Symbol<Strips<R>> }
                        ], 1, m![
                            { Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }),
                            Strip,
                            Out
                        ]>(
                            tile
                        ),
                    ),
                );
            }
            output
        }
    }

    /// FP32 rows times FP32 coefficients plus offsets, rounded once, within 2^-17 of each term: rows as
    /// BF16 high and low parts, coefficients from FP32 `weight` as `[high | high]` and `[low | 0]`.
    #[derive(DeviceSend, Transfer)]
    #[transfer(manual)]
    pub struct Embedding<
        In: AxisName,
        Out: AxisName,
        X: M = m![1],
        Matrix = Linear<Weight<Sides<In>, Stacked<Out>, X>>,
        Offset = HbmTensor<f32, X, m![Out]>,
    > {
        pub weight: Matrix,
        pub bias: Offset,
        pub shape: PhantomData<fn() -> (In, Out, X)>,
    }

    /// One part of tile `at`'s rows, stored beside the other.
    impl<In: AxisName, R: AxisName, S: M, E: M, X: M>
        Module<(
            &DmTensor<bf16, X, Half, S, E>,
            &mut Rows<R, Sides<In>, X>,
            (usize, usize),
        )> for Sides<In>
    {
        type Output = ();

        fn forward(
            &self,
            device: &mut Device,
            (values, parts, (at, part)): (
                &DmTensor<bf16, X, Half, S, E>,
                &mut Rows<R, Sides<In>, X>,
                (usize, usize),
            ),
        ) {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    values.view(),
                    parts
                        .view_mut()
                        .relabel::<X, m![{ Symbol<Strips<R>> }, Strip, Part, In]>()
                        .tile::<m![{ Symbol<Strips<R>> }], 1, m![
                            { Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }),
                            Strip,
                            Part,
                            In
                        ]>(at)
                        .tile::<m![Part], 1, m![
                            { Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }),
                            Strip,
                            Part = 1 #{!} 2,
                            In
                        ]>(part),
                ),
            );
        }
    }

    impl<In: AxisName, Out: AxisName, X: M> Embedding<In, Out, X> {
        pub fn new(
            parts: Parameter<m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }], X>,
            bias: HbmTensor<f32, X, m![Out]>,
        ) -> Self {
            Self {
                weight: Linear::new(parts, ()),
                bias,
                shape: PhantomData,
            }
        }
    }

    /// An [`Embedding`] whose coefficient chunks stay in data memory for the whole launch. The offset
    /// is added before the result rounds once to BF16, within 2^-17 of each term.
    #[derive(DeviceSend, Transfer)]
    pub struct Resident<Embedding>(pub Embedding);

    impl<'x, In: AxisName, Out: AxisName, R: AxisName, X: M, Coefficients, Offset>
        Module<&'x HbmTensor<f32, X, m![R, In]>>
        for Resident<
            Embedding<In, Out, X, Linear<Weight<Sides<In>, Stacked<Out>, X, Coefficients>>, Offset>,
        >
    where
        Coefficients:
            Borrow<HbmTensor<bf16, X, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>>,
        Offset: Borrow<HbmTensor<f32, X, m![Out]>>,
    {
        type Output = Rows<R, Out, X>;

        /// Retain coefficient chunks in data memory while FP32 input strips stream through the
        /// split contractions. Each strip writes its completed BF16 output once.
        fn forward(
            &self,
            device: &mut Device,
            input: &'x HbmTensor<f32, X, m![R, In]>,
        ) -> Self::Output {
            type S<In> = Symbol<Sides<In>>;
            type Chunked<D, Out, X, E> = DmTensor<D, X, Half, Slices<Out>, E>;
            type Lanes<In, Out, X> =
                TrfTensor<bf16, X, Half, Slices<Out>, m![Strip % 8], m![{ S<In> }]>;
            let stacked = self
                .0
                .weight
                .weight
                .tensor()
                .view()
                .relabel::<X, m![Part, Out, { S<In> }]>();
            let coefficients = |device: &mut Device,
                                part: usize|
             -> Chunked<bf16, Out, X, m![Out % 128, { S<In> }]> {
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    stacked.tile::<m![Part], 1, m![Part = 1 # 2, Out, { S<In> }]>(part),
                )
            };
            let (first, second) = (coefficients(device, 0), coefficients(device, 1));
            let bias: &HbmTensor<f32, X, m![Out]> = self.0.bias.borrow();
            let bias =
                contramap::<Feature<f32, Out, X>, { Transport::Tdma }, (), _>(device, bias.view());
            let bias: Operand<Out, X> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    bias.view(),
                );
            let sums = |device: &mut Device,
                        coefficients: &Chunked<bf16, Out, X, m![Out % 128, { S<In> }]>,
                        lanes: &Lanes<In, Out, X>|
             -> Chunked<f32, Out, X, m![Strip % 8, Out % 128]> {
                contract(
                    &mut *device,
                    Contract::<
                        DmTensor<f32, _, _, Slices<Out>, _>,
                        { Transport::Direct(Tu::Main) },
                        Nest<
                            Packets<m![Out % 128, { S<In> } / 16], m![{ S<In> } % 16]>,
                            Packets<m![Out % 128, { S<In> } / 32], m![{ S<In> } % 32]>,
                            Packets<m![Out % 128], m![1]>,
                            Packets<
                                m![Out % 128],
                                m![Strip % 8],
                                Turned<m![Out % 128 / 2, Strip % 8], m![Out % 2]>,
                            >,
                        >,
                    >::then(LaneMode::Interleaved, |x| {
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![Out % 128]>()
                    }),
                    (coefficients.view(), lanes, ()),
                )
            };
            let mut output = hbm();
            for tile in 0..Strips::<R>::SIZE {
                let rows = contramap::<
                    Chunked<f32, Out, X, m![Strip % 8, In]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(
                    device,
                    input
                        .view()
                        .relabel::<X, Banded<R, In>>()
                        .tile::<m![{ Symbol<Strips<R>> }], 1, m![
                            { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }),
                            Strip,
                            In
                        ]>(tile),
                );
                let mut parts: Chunked<bf16, Out, X, m![Strip % 8, Part, In]> = dm();
                map(
                    device,
                    Map::<DmTensor<bf16, _, _, _, m![Strip % 8, In]>>::cast(),
                    (
                        rows.view(),
                        parts
                            .view_mut()
                            .tile::<m![Part], 1, m![Strip % 8, Part = 1 #{!} 2, In]>(0),
                    ),
                );
                let widened: VrfTensor<f32, X, Half, Slices<Out>, m![Strip % 8, In]> =
                    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        parts
                            .view()
                            .tile::<m![Part], 1, m![Strip % 8, Part = 1 # 2, In]>(0),
                    );
                zip_with(
                    device,
                    ZipWith::<DmTensor<bf16, _, _, _, m![Strip % 8, In]>>::on(|x, widened| {
                        x.sub(widened)
                    }),
                    (
                        rows.view(),
                        &widened,
                        parts
                            .view_mut()
                            .tile::<m![Part], 1, m![Strip % 8, Part = 1 #{!} 2, In]>(1),
                    ),
                );
                // SAFETY: a side is its part, then its input; only the axes are renamed.
                let parts = unsafe {
                    parts
                        .view()
                        .reshape::<X, Half, Slices<Out>, m![Strip % 8, { S<In> }]>()
                };
                let lanes: Lanes<In, Out, X> = contramap::<
                    TrfTensor<_, _, _, _, _, _>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, parts);
                let (first, second) = (sums(device, &first, &lanes), sums(device, &second, &lanes));
                let second: VrfTensor<f32, X, Half, Slices<Out>, m![Strip % 8, Out % 128]> =
                    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        second.view(),
                    );
                let sum: Tile<bf16, Out, X> = zip_with(
                    device,
                    ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, (second, bias)| {
                        x.plain().fp(|x| x.add(second)).plus(bias)
                    }),
                    (first.view(), (&second, &bias)),
                );
                Strips::<R>::store(&mut *device, &sum, &mut output, tile);
            }
            output
        }
    }

    /// A timestep's sinusoid: the cosines of its frequencies, then their sines.
    #[derive(Clone, Debug)]
    pub struct Sinusoid;

    impl AxisName for Sinusoid {
        const NAME: Ident = Ident::new("Sinusoid");
        const SIZE: usize = 2 * Frequency::SIZE;
    }

    impl<In: AxisName, Out: AxisName, X: M, Coefficients, Offset>
        Embedding<In, Out, X, Linear<Weight<Sides<In>, Stacked<Out>, X, Coefficients>>, Offset>
    where
        Coefficients:
            Borrow<HbmTensor<bf16, X, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>>,
        Offset: Borrow<HbmTensor<f32, X, m![Out]>>,
    {
        /// FP32 rows through the coefficients, the sums of their two parts and the offset in FP32.
        fn project<R: AxisName>(
            &self,
            device: &mut Device,
            input: &HbmTensor<f32, X, m![R, In]>,
        ) -> HbmTensor<f32, X, m![R, Out]> {
            let parts = Sides::<In>::new().forward(device, input);
            let sums = sums(device, &parts, self.weight.weight.tensor());
            type C<Matrix> = Symbol<Chunk<Matrix>>;
            type Wide<Matrix, X> = DmTensor<
                f32,
                X,
                Half,
                FeatureSlices<Matrix>,
                m![Strip % 32, Matrix % ({ C<Matrix> })],
            >;
            let bias: &HbmTensor<f32, X, m![Out]> = self.bias.borrow();
            let bias = contramap::<
                DmTensor<f32, X, Half, FeatureSlices<Out>, m![Out % ({ C<Out> })]>,
                { Transport::Tdma },
                (),
                _,
            >(device, bias.view());
            let bias: VrfTensor<f32, X, Half, FeatureSlices<Out>, m![Out % ({ C<Out> })]> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    bias.view(),
                );
            let sums = sums
                .view()
                .relabel::<X, m![{ Symbol<Strips<R>> }, Strip, Part, Out]>();
            let mut output = hbm();
            for tile in 0..Strips::<R>::SIZE {
                let part = |device: &mut Device, part: usize| -> Wide<Out, X> {
                    contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                        device,
                        sums.tile::<m![{ Symbol<Strips<R>> }], 1, m![
                            { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }),
                            Strip,
                            Part,
                            Out
                        ]>(tile)
                            .tile::<m![Part], 1, m![
                                { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }),
                                Strip,
                                Part = 1 # 2,
                                Out
                            ]>(part),
                    )
                };
                let (first, second) = (part(device, 0), part(device, 1));
                let second: VrfTensor<
                    f32,
                    X,
                    Half,
                    FeatureSlices<Out>,
                    m![Strip % 32, Out % ({ C<Out> })],
                > = contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    second.view(),
                );
                let sum: Wide<Out, X> = zip_with(
                    device,
                    ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, (second, bias)| {
                        x.plain().fp(|x| x.add(second)).plus(bias)
                    }),
                    (first.view(), (&second, &bias)),
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        sum.view(),
                        output.view_mut().relabel::<X, Banded<R, Out>>().tile::<m![
                            { Symbol<Strips<R>> }
                        ], 1, m![
                            { Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }),
                            Strip,
                            Out
                        ]>(
                            tile
                        ),
                    ),
                );
            }
            output
        }
    }

    /// FP32 rows as their BF16 high and low parts, side by side.
    impl<In: AxisName, R: AxisName, X: M> Module<&HbmTensor<f32, X, m![R, In]>> for Sides<In> {
        type Output = Rows<R, Sides<In>, X>;

        fn forward(
            &self,
            device: &mut Device,
            input: &HbmTensor<f32, X, m![R, In]>,
        ) -> Self::Output {
            type C<W> = Symbol<Chunk<W>>;
            type Values<D, W, X> =
                DmTensor<D, X, Half, FeatureSlices<W>, m![Strip % 32, W % ({ C<W> })]>;
            let mut parts: Rows<R, Sides<In>, X> = hbm();
            for tile in 0..Strips::<R>::SIZE {
                let rows = contramap::<Values<f32, In, X>, { Transport::Tdma }, (), _>(
                    device,
                    input
                        .view()
                        .relabel::<X, Banded<R, In>>()
                        .tile::<m![{ Symbol<Strips<R>> }], 1, m![
                            { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }),
                            Strip,
                            In
                        ]>(tile),
                );
                let high: Values<bf16, In, X> = map(
                    device,
                    Map::<DmTensor<bf16, _, _, _, _>>::cast(),
                    rows.view(),
                );
                let widened: VrfTensor<
                    f32,
                    X,
                    Half,
                    FeatureSlices<In>,
                    m![Strip % 32, In % ({ C<In> })],
                > = contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    high.view(),
                );
                let low: Values<bf16, In, X> = zip_with(
                    device,
                    ZipWith::<DmTensor<bf16, _, _, _, _>>::on(|x, widened| x.sub(widened)),
                    (rows.view(), &widened),
                );
                self.forward(&mut *device, (&high, &mut parts, (tile, 0)));
                self.forward(&mut *device, (&low, &mut parts, (tile, 1)));
            }
            parts
        }
    }

    /// The time embedding of `t` in `[0, 1]`: `[cos | sin](t f)`, `f_j = 10000^(-j / 128)`, then FP32
    /// projection, SiLU and FP32 projection, each within 2^-17 of each term; a load places `f`.
    #[derive(DeviceSend, Transfer)]
    #[transfer(manual)]
    pub struct TimeEmbedding<
        Hidden: AxisName,
        Out: AxisName,
        X: M = m![1],
        First = Embedding<Sinusoid, Hidden, X>,
        Second = Embedding<Hidden, Out, X>,
        Frequencies = HbmTensor<f32, X, m![Frequency]>,
    > {
        pub frequencies: Frequencies,
        pub first: First,
        pub second: Second,
        pub shape: PhantomData<fn() -> (Hidden, Out, X)>,
    }

    impl<Hidden: AxisName, Out: AxisName, X: M> TimeEmbedding<Hidden, Out, X> {
        pub const fn new(
            frequencies: HbmTensor<f32, X, m![Frequency]>,
            first: Embedding<Sinusoid, Hidden, X>,
            second: Embedding<Hidden, Out, X>,
        ) -> Self {
            Self {
                frequencies,
                first,
                second,
                shape: PhantomData,
            }
        }
    }

    impl<Hidden, Out, R, X, First, FirstBias, Second, SecondBias, Frequencies>
        Module<&HbmTensor<f32, X, m![R, 1 # 8]>>
        for TimeEmbedding<
            Hidden,
            Out,
            X,
            Embedding<
                Sinusoid,
                Hidden,
                X,
                Linear<Weight<Sides<Sinusoid>, Stacked<Hidden>, X, First>>,
                FirstBias,
            >,
            Embedding<
                Hidden,
                Out,
                X,
                Linear<Weight<Sides<Hidden>, Stacked<Out>, X, Second>>,
                SecondBias,
            >,
            Frequencies,
        >
    where
        Hidden: AxisName,
        Out: AxisName,
        R: AxisName,
        X: M,
        First: Borrow<
            HbmTensor<bf16, X, m![{ Symbol<Stacked<Hidden>> }, { Symbol<Sides<Sinusoid>> }]>,
        >,
        FirstBias: Borrow<HbmTensor<f32, X, m![Hidden]>>,
        Second: Borrow<HbmTensor<bf16, X, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<Hidden>> }]>>,
        SecondBias: Borrow<HbmTensor<f32, X, m![Out]>>,
        Frequencies: Borrow<HbmTensor<f32, X, m![Frequency]>>,
    {
        type Output = HbmTensor<f32, X, m![R, Out]>;

        fn forward(
            &self,
            device: &mut Device,
            time: &HbmTensor<f32, X, m![R, 1 # 8]>,
        ) -> Self::Output {
            use crate::modules::activation::Silu;
            type Each = m![Strip % 32 # 256];
            type Tiles<X> = DmTensor<f32, X, Half, Each, m![Part, Frequency]>;
            let frequencies: &HbmTensor<f32, X, m![Frequency]> = self.frequencies.borrow();
            let frequencies = contramap::<
                DmTensor<f32, X, Half, Each, m![Frequency]>,
                { Transport::Tdma },
                (),
                _,
            >(device, frequencies.view());
            let mut sinusoids: HbmTensor<f32, X, m![R, Sinusoid]> = hbm();
            for tile in 0..Strips::<R>::SIZE {
                let time = contramap::<
                    DmTensor<f32, X, Half, Each, m![1 # 8]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(
                    device,
                    time.view()
                        .relabel::<X, m![{ Symbol<Strips<R>> }, Strip, 1 # 8]>()
                        .tile::<m![{ Symbol<Strips<R>> }], 1, m![
                            { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }),
                            Strip,
                            1 # 8
                        ]>(tile),
                );
                let time: VrfTensor<f32, X, Half, Each, m![1 # 8]> =
                    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        time.view(),
                    );
                let mut waves = alloc::<Tiles<X>>();
                map(&mut *device, Map::<DmTensor<_, _, _, _, m![1]>, Packets<m![Frequency / 8], m![Frequency % 8]>>::fours(
                    |x| x.mul(&time).cos(),
                ), (
                        frequencies.view(),
                        waves
                            .view_mut()
                            .tile::<m![Part], 1, m![Part = 1 #{!} 2, Frequency]>(0),
                    ));
                map(&mut *device, Map::<DmTensor<_, _, _, _, m![1]>, Packets<m![Frequency / 8], m![Frequency % 8]>>::fours(
                    |x| x.mul(&time).sin(),
                ), (
                        frequencies.view(),
                        waves
                            .view_mut()
                            .tile::<m![Part], 1, m![Part = 1 #{!} 2, Frequency]>(1),
                    ));
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        waves.view(),
                        sinusoids
                            .view_mut()
                            .relabel::<X, m![{ Symbol<Strips<R>> }, Strip, Part, Frequency]>()
                            .tile::<m![{ Symbol<Strips<R>> }], 1, m![
                                { Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }),
                                Strip,
                                Part,
                                Frequency
                            ]>(tile),
                    ),
                );
            }
            let hidden = self.first.project(device, &sinusoids);
            let hidden = Silu.forward(&mut *device, &hidden);
            self.second.project(device, &hidden)
        }
    }

    /// BF16 `rows` through the BF16 `weight` as FP32 sums, a strip at a time past the whole weight.
    fn sums<In: AxisName, Out: AxisName, R: AxisName, X: M>(
        device: &mut Device,
        rows: &Rows<R, In, X>,
        weight: &HbmTensor<bf16, X, m![Out, In]>,
    ) -> HbmTensor<f32, X, m![R, Out]> {
        type Resident<In, Out, X, E> = DmTensor<bf16, X, OutputHalf<Out>, Parts<In, Out>, E>;
        type Place<R, W> = m![{ Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }), Strip, W];
        type Target<R, W> = m![{ Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }), Strip, W];
        type Batch<In, Out> = m![
            Strip / 32 = 1 #{!} 2,
            Strip % 32,
            Out % ({ Block<In, Out> }) / 2,
            Out % 2
        ];
        let weight: Resident<In, Out, X, m![Out % ({ Block<In, Out> }), In % ({ Share<In> })]> =
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, weight.view());
        let rows = view::relabel::<HbmTensorView<_, X, Banded<R, In>>, _>(rows.view());
        let mut output = hbm();
        for strip in 0..Strips::<R>::SIZE {
            let landed: Resident<In, Out, X, m![Strip, In % ({ Share<In> })]> =
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    view::tile::<m![{ Symbol<Strips<R>> }], 1, Place<R, In>, _>(
                        rows.clone(),
                        strip,
                    ),
                );
            let mut sums: DmTensor<
                f32,
                X,
                OutputHalf<Out>,
                Met<In, Out>,
                m![Strip, Out % ({ Block<In, Out> }) / 2, Out % 2],
            > = dm();
            #[unroll]
            for batch in 0..2 {
                let lanes: TrfTensor<
                    bf16,
                    X,
                    OutputHalf<Out>,
                    Parts<In, Out>,
                    m![Strip % 8],
                    m![Strip % 32 / 8, In % ({ Share<In> })],
                > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    view::tile::<
                        m![Strip / 32],
                        1,
                        m![Strip / 32 = 1 # 2, Strip % 32, In % ({ Share<In> })],
                        _,
                    >(landed.view(), batch),
                );
                contract(
                    device,
                    Contract::<
                        DmTensor<f32, X, OutputHalf<Out>, Met<In, Out>, m![1]>,
                        { Transport::Direct(Tu::Main) },
                        Nest<
                            Packets<
                                m![Out % ({ Block<In, Out> }), In % ({ Share<In> }) / 16],
                                m![In % 16],
                            >,
                            Packets<
                                m![
                                    Out % ({ Block<In, Out> }),
                                    In % ({ Share<In> }) / 32,
                                    Strip % 32 / 8
                                ],
                                m![In % 32],
                            >,
                            Packets<m![Out % ({ Block<In, Out> }), Strip % 32 / 8], m![1]>,
                            Packets<
                                m![Out % ({ Block<In, Out> }), Strip % 32 / 8],
                                m![Strip % 8],
                                Turned<
                                    m![Out % ({ Block<In, Out> }) / 2, Strip % 32 / 8, Strip % 8],
                                    m![Out % 2],
                                >,
                            >,
                        >,
                    >::then(LaneMode::Interleaved, |x| {
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![
                            Out % ({ Block<In, Out> }),
                            Strip % 32 / 8
                        ]>()
                    }),
                    (
                        weight.view(),
                        &lanes,
                        view::tile::<m![Strip / 32], 1, Batch<In, Out>, _>(sums.view_mut(), batch),
                    ),
                );
            }
            let strips = view::relabel::<HbmTensorViewMut<_, X, Banded<R, Out>>, _>(
                HbmTensor::view_mut(&mut output),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    sums.view(),
                    view::tile::<m![{ Symbol<Strips<R>> }], 1, Target<R, Out>, _>(strips, strip),
                ),
            );
        }
        output
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::functional::normalization::tests::random;
        use crate::functional::shape::Sum;
        use crate::tests::DEVICE;
        use furiosa_opt_std::runtime::launch;
        use std::iter;

        struct Fixture;

        axes![Text = 64, Audio = 64, Video = 128, Hidden = 5376];

        type Sequence = Sum<Text, Sum<Audio, Video>>;

        axes![Encoded = 5120, Envelope = 128];

        axes![Velocity = 96];

        axes![Patch = 96];

        axes![Embedded = 2688, Steps = 64];

        /// `[high | high]` then `[low | 0]` of FP32 coefficients by output, for an [`Embedding`].
        impl Fixture {
            fn stacked(weight: &[f32], inputs: usize) -> Vec<bf16> {
                let high: Vec<bf16> = weight.iter().map(|w| bf16::from_f32(*w)).collect();
                let low: Vec<bf16> = weight
                    .iter()
                    .zip(&high)
                    .map(|(w, h)| bf16::from_f32(w - h.to_f32()))
                    .collect();
                let outputs = weight.len() / inputs;
                let zero = bf16::from_f32(0.0);
                let mut stacked = Vec::with_capacity(4 * weight.len());
                for o in 0..outputs {
                    stacked.extend_from_slice(&high[o * inputs..][..inputs]);
                    stacked.extend_from_slice(&high[o * inputs..][..inputs]);
                }
                for o in 0..outputs {
                    stacked.extend_from_slice(&low[o * inputs..][..inputs]);
                    stacked.extend(iter::repeat_n(zero, inputs));
                }
                stacked
            }
        }

        #[device(chip = 1)]
        fn biased(
            device: &mut Device,
            projection: &Biased<Encoded, Hidden>,
            input: &Rows<Envelope, Encoded>,
        ) -> Rows<Envelope, Hidden> {
            projection.forward(device, input)
        }

        /// Rows projected with an offset give `bf16(x . w + b)`, the FP64 sum rounded once, within FP32
        /// accumulation error; the rows at both ends of both tiles are checked whole.
        #[tokio::test(flavor = "current_thread")]
        async fn offsets_join_the_sum_before_rounding() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let (inputs, outputs) = (Encoded::SIZE, Hidden::SIZE);
            let rows = random(Envelope::SIZE * inputs, 0x2545_f491_4f6c_dd1d);
            let weight = random(outputs * inputs, 0x9e37_79b9_7f4a_7c15);
            let bias: Vec<f32> = (0..outputs)
                .map(|o| (o % 97) as f32 * 0.25 - 12.0)
                .collect();
            let projection = Biased::new(
                Parameter::new(
                    HostTensor::<bf16, m![Hidden, Encoded]>::from_vec(weight.clone())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                ),
                HostTensor::<f32, m![Hidden]>::from_vec(bias.clone())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            );
            let input = HostTensor::<bf16, m![Envelope, Encoded]>::from_vec(rows.clone())
                .to_hbm::<m![1], m![Envelope, Encoded]>(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(biased, (&mut device, &projection, &input))
                .await
                .unwrap()
                .to_host::<m![Envelope, Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for row in [0, 63, 64, 127] {
                for column in 0..outputs {
                    let expected: f64 = rows[row * inputs..][..inputs]
                        .iter()
                        .zip(&weight[column * inputs..][..inputs])
                        .map(|(x, w)| f64::from(x.to_f32()) * f64::from(w.to_f32()))
                        .sum::<f64>()
                        + f64::from(bias[column]);
                    let got = f64::from(output[row * outputs + column].to_f32());
                    assert!(
                        (got - expected).abs() <= expected.abs() / 256.0 + 0.01,
                        "row {row} column {column}: {got} vs {expected}"
                    );
                }
            }
        }

        #[device(chip = 1)]
        fn precise(
            device: &mut Device,
            projection: &Precise<Hidden, Velocity>,
            input: &Rows<Sequence, Hidden>,
        ) -> HbmTensor<f32, m![1], m![Sequence, Velocity]> {
            projection.forward(device, input)
        }

        /// BF16 rows times FP32 coefficients plus FP32 offsets give the FP64 product within 2^-17 of
        /// its summed term magnitudes, though the contraction itself multiplies BF16.
        #[tokio::test(flavor = "current_thread")]
        async fn projects_with_fp32_coefficients() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let (inputs, outputs) = (Hidden::SIZE, Velocity::SIZE);
            let rows = random(Sequence::SIZE * inputs, 0x2545_f491_4f6c_dd1d);
            let weight: Vec<f32> = (0..outputs * inputs)
                .map(|index| ((index * 2_654_435_761) % 1_000_003) as f32 / 1_000_003.0 - 0.5)
                .collect();
            let bias: Vec<f32> = (0..outputs).map(|o| o as f32 * 0.137 - 3.0).collect();
            let high: Vec<bf16> = weight.iter().map(|w| bf16::from_f32(*w)).collect();
            let low: Vec<bf16> = weight
                .iter()
                .zip(&high)
                .map(|(w, h)| bf16::from_f32(w - h.to_f32()))
                .collect();
            let projection = Precise::new(
                Parameter::new(
                    HostTensor::<bf16, m![{ Symbol<Stacked<Velocity>> }, Hidden]>::from_vec(
                        high.into_iter().chain(low).collect::<Vec<bf16>>(),
                    )
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                ),
                HostTensor::<f32, m![Velocity]>::from_vec(bias.clone())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            );
            let input = HostTensor::<bf16, m![Sequence, Hidden]>::from_vec(rows.clone())
                .to_hbm::<m![1], m![Sequence, Hidden]>(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(precise, (&mut device, &projection, &input))
                .await
                .unwrap()
                .to_host::<m![Sequence, Velocity]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (index, got) in output.iter().enumerate() {
                let (row, column) = (index / outputs, index % outputs);
                let terms = rows[row * inputs..][..inputs]
                    .iter()
                    .zip(&weight[column * inputs..][..inputs])
                    .map(|(x, w)| f64::from(x.to_f32()) * f64::from(*w));
                let (sum, magnitude) = terms.fold((0.0, 0.0), |(s, m), t| (s + t, m + t.abs()));
                let expected = sum + f64::from(bias[column]);
                assert!(
                    (f64::from(*got) - expected).abs() <= magnitude / f64::from(1 << 17) + 1e-6,
                    "row {row} column {column}: {got} vs {expected} (terms {magnitude})"
                );
            }
        }

        #[device(chip = 1)]
        fn embedded(
            device: &mut Device,
            embedding: &Resident<Embedding<Patch, Hidden>>,
            input: &HbmTensor<f32, m![1], m![Sequence, Patch]>,
        ) -> Rows<Sequence, Hidden> {
            embedding.forward(device, input)
        }

        /// FP32 latent rows times FP32 coefficients plus FP32 offsets give the FP64 product rounded
        /// once to BF16, within 2^-17 of its summed term magnitudes before the rounding.
        #[tokio::test(flavor = "current_thread")]
        async fn embeds_fp32_rows() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let (inputs, outputs) = (Patch::SIZE, Hidden::SIZE);
            let rows: Vec<f32> = (0..Sequence::SIZE * inputs)
                .map(|index| ((index * 2_246_822_519) % 999_983) as f32 / 333_327.0 - 1.5)
                .collect();
            let weight: Vec<f32> = (0..outputs * inputs)
                .map(|index| ((index * 2_654_435_761) % 1_000_003) as f32 / 1_000_003.0 - 0.5)
                .collect();
            let bias: Vec<f32> = (0..outputs)
                .map(|o| (o % 97) as f32 * 0.041 - 2.0)
                .collect();
            let high: Vec<bf16> = weight.iter().map(|w| bf16::from_f32(*w)).collect();
            let low: Vec<bf16> = weight
                .iter()
                .zip(&high)
                .map(|(w, h)| bf16::from_f32(w - h.to_f32()))
                .collect();
            let zero = bf16::from_f32(0.0);
            let mut stacked = Vec::with_capacity(4 * outputs * inputs);
            for o in 0..outputs {
                stacked.extend_from_slice(&high[o * inputs..][..inputs]);
                stacked.extend_from_slice(&high[o * inputs..][..inputs]);
            }
            for o in 0..outputs {
                stacked.extend_from_slice(&low[o * inputs..][..inputs]);
                stacked.extend(iter::repeat_n(zero, inputs));
            }
            let embedding =
                Resident(
                    Embedding::new(
                        Parameter::new(
                            HostTensor::<
                                bf16,
                                m![{ Symbol<Stacked<Hidden>> }, { Symbol<Sides<Patch>> }],
                            >::from_vec(stacked)
                            .to_hbm(&mut device.pdma)
                            .await
                            .unwrap(),
                        ),
                        HostTensor::<f32, m![Hidden]>::from_vec(bias.clone())
                            .to_hbm(&mut device.pdma)
                            .await
                            .unwrap(),
                    ),
                );
            let input = HostTensor::<f32, m![Sequence, Patch]>::from_vec(rows.clone())
                .to_hbm::<m![1], m![Sequence, Patch]>(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(embedded, (&mut device, &embedding, &input))
                .await
                .unwrap()
                .to_host::<m![Sequence, Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (index, got) in output.iter().enumerate() {
                let (row, column) = (index / outputs, index % outputs);
                let terms = rows[row * inputs..][..inputs]
                    .iter()
                    .zip(&weight[column * inputs..][..inputs])
                    .map(|(x, w)| f64::from(*x) * f64::from(*w));
                let (sum, magnitude) = terms.fold((0.0, 0.0), |(s, m), t| (s + t, m + t.abs()));
                let expected = sum + f64::from(bias[column]);
                let bound = magnitude / f64::from(1 << 17) + expected.abs() / 256.0 + 1e-6;
                assert!(
                    (f64::from(got.to_f32()) - expected).abs() <= bound,
                    "row {row} column {column}: {} vs {expected}",
                    got.to_f32()
                );
            }
        }
        #[device(chip = 1)]
        fn time_embedded(
            device: &mut Device,
            embedding: &TimeEmbedding<Hidden, Embedded>,
            time: &HbmTensor<f32, m![1], m![Steps, 1 # 8]>,
        ) -> HbmTensor<f32, m![1], m![Steps, Embedded]> {
            embedding.forward(device, time)
        }
        /// The video and audio timesteps' embeddings match the FP64 definition, cosines first, to
        /// within 1e-4 of the embedding's RMS.
        #[tokio::test(flavor = "current_thread")]
        async fn embeds_two_timesteps() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let (sinusoid, hidden, out) = (Sinusoid::SIZE, Hidden::SIZE, Embedded::SIZE);
            let coefficients = |count: usize, seed: usize| -> Vec<f32> {
                (0..count)
                    .map(|index| {
                        ((index * 2_654_435_761 + seed) % 1_000_003) as f32 / 4_000_012.0 - 0.125
                    })
                    .collect()
            };
            let (first, second) = (
                coefficients(hidden * sinusoid, 7),
                coefficients(out * hidden, 11),
            );
            let first_bias: Vec<f32> = (0..hidden).map(|o| (o % 89) as f32 * 0.011 - 0.5).collect();
            let second_bias: Vec<f32> = (0..out).map(|o| (o % 83) as f32 * 0.013 - 0.5).collect();
            let frequencies: Vec<f32> = (0..Frequency::SIZE)
                .map(|j| (-(10000f32.ln()) * j as f32 / Frequency::SIZE as f32).exp())
                .collect();
            let times = [0.0f32, 0.683_421];
            let embedding = TimeEmbedding::new(
                HostTensor::<f32, m![Frequency]>::from_vec(frequencies.clone())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                Embedding::new(
                    Parameter::new(
                        HostTensor::<
                            bf16,
                            m![{ Symbol<Stacked<Hidden>> }, { Symbol<Sides<Sinusoid>> }],
                        >::from_vec(Fixture::stacked(&first, sinusoid))
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                    ),
                    HostTensor::<f32, m![Hidden]>::from_vec(first_bias.clone())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                ),
                Embedding::new(
                    Parameter::new(
                        HostTensor::<
                            bf16,
                            m![{ Symbol<Stacked<Embedded>> }, { Symbol<Sides<Hidden>> }],
                        >::from_vec(Fixture::stacked(&second, hidden))
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                    ),
                    HostTensor::<f32, m![Embedded]>::from_vec(second_bias.clone())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                ),
            );
            let mut steps = vec![0.0f32; Steps::SIZE * 8];
            steps[0] = times[0];
            steps[8] = times[1];
            let time = HostTensor::<f32, m![Steps, 1 # 8]>::from_vec(steps)
                .to_hbm::<m![1], m![Steps, 1 # 8]>(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(time_embedded, (&mut device, &embedding, &time))
                .await
                .unwrap()
                .to_host::<m![Steps, Embedded]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (row, t) in times.iter().enumerate() {
                let waves: Vec<f64> = (0..sinusoid)
                    .map(|j| {
                        let angle = f64::from(*t) * f64::from(frequencies[j % Frequency::SIZE]);
                        if j < Frequency::SIZE {
                            angle.cos()
                        } else {
                            angle.sin()
                        }
                    })
                    .collect();
                let hidden_values: Vec<f64> = (0..hidden)
                    .map(|o| {
                        let x = waves
                            .iter()
                            .zip(&first[o * sinusoid..][..sinusoid])
                            .map(|(e, w)| e * f64::from(*w))
                            .sum::<f64>()
                            + f64::from(first_bias[o]);
                        x / (1.0 + (-x).exp())
                    })
                    .collect();
                let expected: Vec<f64> = (0..out)
                    .map(|o| {
                        hidden_values
                            .iter()
                            .zip(&second[o * hidden..][..hidden])
                            .map(|(h, w)| h * f64::from(*w))
                            .sum::<f64>()
                            + f64::from(second_bias[o])
                    })
                    .collect();
                let rms = (expected.iter().map(|e| e * e).sum::<f64>() / out as f64).sqrt();
                let worst = expected
                    .iter()
                    .enumerate()
                    .map(|(o, e)| (f64::from(output[row * out + o]) - e).abs())
                    .fold(0.0, f64::max);
                assert!(
                    worst <= 1e-4 * rms,
                    "timestep {t}: worst {worst} of rms {rms}"
                );
            }
        }
    }
}

mod refiner {
    //! The text refiner's layers.

    use super::super::{
        Attended, Chips, Expanded, Head, Hidden, PromptRow, RefinerLayer, SCALE, Width,
    };
    use super::span::{Attend, Visible};
    use super::tile::Tile;
    use crate::Module;
    use crate::functional::activation::swiglu::GateUp;
    use crate::functional::attention::full::Joint;
    use crate::modules::attention::NormalizedQkv;
    use crate::tensor::memory::Dram;
    use crate::tensor::prelude::*;

    /// A refiner layer over the prompt's rows, the same on every chip, with all of their heads.
    impl Module<(Hidden<PromptRow>, &Visible<Chips>)>
        for RefinerLayer<Width, Attended, Expanded, &Dram>
    {
        type Output = Hidden<PromptRow>;

        const TOPOLOGY: Topology = super::TOPOLOGY;

        fn forward(
            &self,
            device: &mut Device,
            (input, visible): (Hidden<PromptRow>, &Visible<Chips>),
        ) -> Self::Output {
            let NormalizedQkv {
                projection: joint,
                q_norm,
                k_norm,
            } = &self.attn.qkv.projection;
            let rows = self.norm1.forward(device, &input);
            let [query, key, value] = Tile::<Width, Joint<Attended>, PromptRow>::split(
                device,
                &rows,
                joint.weight.parts.tensor(),
            );
            let query = q_norm.forward(device, &query);
            let key = k_norm.forward(device, &key);
            let attend =
                Attend::<Head, { Head::SIZE }>::new(const { f32::from_bits(SCALE as u32) });
            let attended = attend.rows(device, [&query, &key, &value], visible);
            let weight = self.attn.o_proj.weight.tensor();
            let branch = Tile::<Attended, Width, PromptRow>::project(device, &attended, weight);
            let hidden = self.attention_add.forward(device, (&input, &branch));
            let rows = self.norm2.forward(device, &hidden);
            let weight = self.mlp.fc1.weight.tensor();
            let rows = Tile::<Width, GateUp<Expanded>, PromptRow>::project(device, &rows, weight);
            let rows = self.mlp.activation.forward(device, &rows);
            let weight = self.mlp.fc2.weight.tensor();
            let branch = Tile::<Expanded, Width, PromptRow>::project(device, &rows, weight);
            self.mlp_add.forward(device, (&hidden, &branch))
        }
    }
}

mod head {
    //! The modulation and the norm of a modality's final head, one timestep a modality.

    use super::super::{FinalNorm, Modulation, Shift, ShiftScale, Timestep};
    use super::split::{
        Banded, Block, Feature, Half, Met, Operand, OutputHalf, Parts, Rows, Share, Slices, Strip,
        Strips, Tile,
    };
    use crate::Module;
    use crate::modules::linear::Linear;
    use crate::primitives::contract::{LaneMode, Nest};
    use crate::primitives::order::{Lanes as _, Packets, Turned};
    use crate::primitives::reduce::Along;
    use crate::primitives::{Contract, Map, Reduce, Transport, contract, contramap, map, reduce};
    use crate::tensor::memory::Memory;
    use crate::tensor::prelude::*;
    use crate::tensor::{hbm, view};
    use std::borrow::Borrow;

    axes![Part = 2];

    type Eights<W> = Packets<m![Strip % 8, W % 128 / 8], m![W % 8]>;
    type RowOperand<W, X> = VrfTensor<f32, X, Half, Slices<W>, m![Strip % 8, 1 # 8]>;

    impl<R: AxisName, W: AxisName, const EPSILON: usize, X: M, T>
        Module<(&Rows<R, W, X>, &Shift<W, X>)> for FinalNorm<W, EPSILON, X, T>
    where
        T: Borrow<HbmTensor<bf16, X, m![W]>>,
    {
        type Output = Rows<R, W, X>;

        fn forward(
            &self,
            device: &mut Device,
            (input, (shift, scale)): (&Rows<R, W, X>, &Shift<W, X>),
        ) -> Self::Output {
            let land = |device: &mut Device, vector: &HbmTensor<bf16, X, m![W]>| {
                contramap::<Feature<bf16, W, X>, { Transport::Tdma }, (), _>(device, vector.view())
            };
            let widen = |device: &mut Device, vector: &HbmTensor<bf16, X, m![W]>| {
                let vector = land(device, vector);
                contramap::<Operand<W, X>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    vector.view(),
                )
            };
            let weight = widen(device, self.weight.tensor());
            let scale = land(device, scale);
            let gain = map(
                device,
                Map::<Operand<W, X>, Packets<m![W % 128 / 8], m![W % 8]>>::fours(|x| {
                    x.add(1.0_f32)
                }),
                scale.view(),
            );
            let shift = widen(device, shift);
            let mut output = hbm();
            for strip in 0..Strips::<R>::SIZE {
                type Place<R, W> =
                    m![{ Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }), Strip, W];
                let rows = view::relabel::<HbmTensorView<_, X, Banded<R, W>>, _>(input.view());
                let rows = contramap::<Tile<bf16, W, X>, { Transport::Tdma }, (), _>(
                    device,
                    view::tile::<m![{ Symbol<Strips<R>> }], 1, Place<R, W>, _>(rows, strip),
                );
                let variance = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        DmTensor<f32, X, Half, m![Strip % 32 / 8, 64], m![Strip % 8, 1 # 8]>,
                        Along<W, Eights<W>, m![Strip % 8], m![1 # 8], true>,
                    >::on(
                        |x| x.fours().square(),
                        |sum| {
                            sum.div(const { W::SIZE as f32 }).pad().plus(
                                const {
                                    f32::from_bits(EPSILON as u32) / <m![W / 128] as M>::SIZE as f32
                                },
                            )
                        },
                    ),
                    rows.view(),
                );
                let variance: DmTensor<f32, X, Half, Slices<W>, m![Strip % 8, 1 # 8]> =
                    view::relabel(variance);
                let inverse = map(
                    device,
                    Map::<RowOperand<W, X>, Packets<m![Strip % 8], m![1 # 8]>, { Tu::Sub }>::on(
                        |square| square.first().rsqrt().pad(),
                    ),
                    variance.view(),
                );
                let normalized = map(
                    device,
                    Map::<Tile<bf16, W, X>, Eights<W>>::fours(|x| x.mul(&inverse).mul1(&weight)),
                    rows.view(),
                );
                let modulated = map(
                    device,
                    Map::<Tile<bf16, W, X>, Eights<W>>::fours(|x| x.mul(&gain).add(&shift)),
                    normalized.view(),
                );
                Strips::<R>::store(device, &modulated, &mut output, strip);
            }
            output
        }
    }

    impl<const TIMESTEP: usize, In: AxisName, W: AxisName, C: M + 'static, X: Memory>
        Module<&HbmTensor<f32, C, m![Timestep, In]>> for Modulation<TIMESTEP, In, W, C, X>
    where
        X::Tensor<bf16, C, m![{ Symbol<ShiftScale<W>> }, In]>:
            Borrow<HbmTensor<bf16, C, m![{ Symbol<ShiftScale<W>> }, In]>>,
        X::Tensor<f32, C, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>:
            Borrow<HbmTensor<f32, C, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>>,
    {
        type Output = Shift<W, C>;

        fn forward(
            &self,
            device: &mut Device,
            time: &HbmTensor<f32, C, m![Timestep, In]>,
        ) -> Self::Output {
            let Linear { weight, bias } = &self.linear;
            let projected =
                Self::project::<ShiftScale<W>>(device, time, weight.borrow(), bias.borrow());
            let projected =
                view::relabel::<HbmTensorView<_, C, m![Timestep, Part, W]>, _>(projected.view());
            let part = |device: &mut Device, part: usize| {
                let row = view::tile::<m![Timestep], 1, m![Timestep = 1 # 2, Part, W], _>(
                    projected.clone(),
                    TIMESTEP,
                );
                let row =
                    view::tile::<m![Part], 1, m![Timestep = 1 # 2, Part = 1 # 2, W], _>(row, part);
                let mut vector: HbmTensor<bf16, C, m![W]> = hbm();
                contramap::<_, { Transport::Tdma }, (), _>(device, (row, vector.view_mut()));
                vector
            };
            (part(device, 0), part(device, 1))
        }
    }
    impl<const TIMESTEP: usize, In: AxisName, W: AxisName, C: M + 'static, X: Memory>
        Modulation<TIMESTEP, In, W, C, X>
    {
        /// The SiLU of both timesteps, rounded to BF16, through `weight`, each sum and its bias
        /// rounded once.
        fn project<Out: AxisName>(
            device: &mut Device,
            time: &HbmTensor<f32, C, m![Timestep, In]>,
            weight: &HbmTensor<bf16, C, m![Out, In]>,
            bias: &HbmTensor<f32, C, m![Out, 1 # 8]>,
        ) -> HbmTensor<bf16, C, m![Timestep, Out]> {
            type Resident<D, In, Out, C, E> = DmTensor<D, C, OutputHalf<Out>, Parts<In, Out>, E>;
            let activated = super::activate(device, time.view());
            let activated: Resident<bf16, In, Out, C, m![Timestep, In % ({ Share<In> })]> =
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    activated.view(),
                );
            let weight: Resident<
                bf16,
                In,
                Out,
                C,
                m![Out % ({ Block<In, Out> }), In % ({ Share<In> })],
            > = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                weight.view(),
            );
            let bias: Resident<f32, In, Out, C, m![Out % ({ Block<In, Out> }), 1 # 8]> =
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    bias.view(),
                );
            // The parts add equal shares, which are exact: a power of two divides the bias.
            let shares: VrfTensor<
                f32,
                C,
                OutputHalf<Out>,
                Parts<In, Out>,
                m![Out % ({ Block<In, Out> }), 1 # 8],
            > =
                map(
                    device,
                    Map::<
                        VrfTensor<f32, _, _, _, _>,
                        Packets<m![Out % ({ Block<In, Out> })], m![1 # 8]>,
                    >::on(|x| {
                        x.first()
                            .mul(const { <Share<In> as M>::SIZE as f32 / In::SIZE as f32 })
                            .pad()
                    }),
                    bias.view(),
                );
            let lanes: TrfTensor<
                bf16,
                C,
                OutputHalf<Out>,
                Parts<In, Out>,
                m![Timestep],
                m![1, In % ({ Share<In> })],
            > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                activated.view(),
            );
            let projected: DmTensor<
                bf16,
                C,
                OutputHalf<Out>,
                Met<In, Out>,
                m![Timestep, Out % ({ Block<In, Out> }) / 4, Out % 4],
            > = contract(
                device,
                Contract::<
                    DmTensor<bf16, C, OutputHalf<Out>, Met<In, Out>, _>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<
                            m![Out % ({ Block<In, Out> }), In % ({ Share<In> }) / 16],
                            m![In % 16],
                        >,
                        Packets<
                            m![Out % ({ Block<In, Out> }), In % ({ Share<In> }) / 32, 1],
                            m![In % 32],
                        >,
                        Packets<m![Out % ({ Block<In, Out> }), 1], m![1]>,
                        Packets<
                            m![Out % ({ Block<In, Out> }), 1],
                            m![Timestep # 8],
                            Turned<m![Out % ({ Block<In, Out> }) / 4, 1, Timestep], m![Out % 4]>,
                        >,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.plain()
                        .plus(&shares)
                        .reduce_slices::<{ ReduceOp::Sum }, _, m![Out % ({ Block<In, Out> }), 1]>()
                }),
                (weight.view(), &lanes, ()),
            );
            let mut output = hbm();
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (projected.view(), HbmTensor::view_mut(&mut output)),
            );
            output
        }
    }
}

mod rows {
    //! Copies between the rows of a request's text, audio and video and its joined rows.

    use super::super::RowInputs;
    use crate::functional::shape::Run;
    use crate::primitives::contramap::Fill;
    use crate::primitives::{Transport, contramap};
    use crate::tensor::{hbm, prelude::*, view};
    use std::marker::PhantomData;

    type Rows<R, W, C> = HbmTensor<bf16, C, m![R, W]>;

    /// The copies of `T`, `A` and `V` rows, in that order, into the leading `work` of `R` rows.
    pub(in super::super) struct Layout<R, T, A, V> {
        source: [usize; 3],
        rows: [usize; 3],
        target: [usize; 3],
        work: usize,
        shape: PhantomData<(R, T, A, V)>,
    }

    impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName, C: M> RowInputs<R, T, A, V, C> {
        /// Reads each count once and bounds every copy by its allocations; copies that lie within
        /// them, in order, stay as they are.
        pub(in super::super) fn read(&self) -> Layout<R, T, A, V> {
            let counts = &self.counts;
            let work = counts[9].extent::<m![R]>().min(R::SIZE);
            let bound = |[source, rows, target]: [usize; 3], capacity: usize, before: usize| {
                let source = source.min(capacity);
                let target = target.min(work).max(before);
                (
                    source,
                    target,
                    rows.min(capacity - source).min(work - target),
                )
            };
            let text = bound(
                [
                    counts[0].extent::<m![T]>(),
                    counts[3].extent::<m![T]>(),
                    counts[6].extent::<m![R]>(),
                ],
                T::SIZE,
                0,
            );
            let audio = bound(
                [
                    counts[1].extent::<m![A]>(),
                    counts[4].extent::<m![A]>(),
                    counts[7].extent::<m![R]>(),
                ],
                A::SIZE,
                text.1 + text.2,
            );
            let video = bound(
                [
                    counts[2].extent::<m![V]>(),
                    counts[5].extent::<m![V]>(),
                    counts[8].extent::<m![R]>(),
                ],
                V::SIZE,
                audio.1 + audio.2,
            );
            Layout {
                source: [text.0, audio.0, video.0],
                target: [text.1, audio.1, video.1],
                rows: [text.2, audio.2, video.2],
                work,
                shape: PhantomData,
            }
        }
    }

    impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName> Layout<R, T, A, V> {
        /// The joined rows: the copies bit for bit, positive zero between them, and nothing past the
        /// work.
        pub(in super::super) fn join<W: AxisName, C: M>(
            &self,
            device: &mut Device,
            (text, audio, video): (&Rows<T, W, C>, &Rows<A, W, C>, &Rows<V, W, C>),
        ) -> Rows<R, W, C> {
            let mut output = hbm();
            let [source, target, rows] = [self.source, self.target, self.rows];
            copy(device, text, &mut output, (source[0], target[0], rows[0]));
            copy(device, audio, &mut output, (source[1], target[1], rows[1]));
            copy(device, video, &mut output, (source[2], target[2], rows[2]));
            let ends = [
                target[0] + rows[0],
                target[1] + rows[1],
                target[2] + rows[2],
            ];
            clear(device, &mut output, 0, target[0]);
            clear(device, &mut output, ends[0], target[1] - ends[0]);
            clear(device, &mut output, ends[1], target[2] - ends[1]);
            clear(device, &mut output, ends[2], self.work - ends[2]);
            output
        }

        /// The rows of modality `SLOT` at the places its copy read, zero in every other.
        pub(in super::super) fn extract<const SLOT: usize, O: AxisName, W: AxisName, C: M>(
            &self,
            device: &mut Device,
            joined: &Rows<R, W, C>,
        ) -> Rows<O, W, C> {
            const { assert!([T::SIZE, A::SIZE, V::SIZE][SLOT] == O::SIZE) }
            let (at, rows) = (self.source[SLOT], self.rows[SLOT]);
            let mut output = hbm();
            copy(device, joined, &mut output, (self.target[SLOT], at, rows));
            clear(device, &mut output, 0, at);
            clear(device, &mut output, at + rows, O::SIZE - (at + rows));
            output
        }
    }

    /// Copies `rows` rows from row `from` of `source` to row `to` of `output`, in the longest strips
    /// that the rows left fill.
    #[inline(always)]
    fn copy<S: AxisName, O: AxisName, W: AxisName, C: M>(
        device: &mut Device,
        source: &Rows<S, W, C>,
        output: &mut Rows<O, W, C>,
        (from, to, rows): (usize, usize, usize),
    ) {
        if const { S::SIZE >= 8192 && O::SIZE >= 8192 } {
            for index in 0..rows / 8192 {
                let at = index * 8192;
                piece::<_, _, _, _, 8192>(device, source, output, (from + at, to + at));
            }
        }
        strips::<_, _, _, _, 1024, 8192>(device, source, output, (from, to, rows));
        strips::<_, _, _, _, 256, 1024>(device, source, output, (from, to, rows));
        strips::<_, _, _, _, 64, 256>(device, source, output, (from, to, rows));
        strips::<_, _, _, _, 16, 64>(device, source, output, (from, to, rows));
        strips::<_, _, _, _, 1, 16>(device, source, output, (from, to, rows));
    }

    /// Copies the rows that strips of `LONGER` rows leave, as far as they fill strips of `N`.
    #[inline(always)]
    fn strips<S: AxisName, O: AxisName, W: AxisName, C: M, const N: usize, const LONGER: usize>(
        device: &mut Device,
        source: &Rows<S, W, C>,
        output: &mut Rows<O, W, C>,
        (from, to, rows): (usize, usize, usize),
    ) {
        if const { S::SIZE >= N && O::SIZE >= N } {
            // The places follow from the count, not from a cursor that every later address would read.
            let first = rows / LONGER * LONGER;
            for index in 0..rows % LONGER / N {
                let at = first + index * N;
                piece::<_, _, _, _, N>(device, source, output, (from + at, to + at));
            }
        }
    }

    /// Copies the `N` rows from row `from` to row `to`.
    #[inline(always)]
    fn piece<S: AxisName, O: AxisName, W: AxisName, C: M, const N: usize>(
        device: &mut Device,
        source: &Rows<S, W, C>,
        output: &mut Rows<O, W, C>,
        (from, to): (usize, usize),
    ) {
        type Strip<const N: usize> = Symbol<Run<N>>;
        let source = view::tile::<m![S], N, m![S = ({ Strip<N> }) # S, W], _>(source.view(), from);
        let target =
            view::tile::<m![O], N, m![O = ({ Strip<N> }) #{!} O, W], _>(output.view_mut(), to);
        // The rows of both tiles are in order; only their axes are renamed.
        let source = view::relabel::<HbmTensorView<_, C, m![{ Strip<N> } # S, W]>, _>(source);
        let target = view::relabel::<HbmTensorViewMut<_, C, m![{ Strip<N> } #{!} O, W]>, _>(target);
        contramap::<_, { Transport::Tdma }, (), _>(device, (source, target));
    }

    /// Writes `count` rows of zeros from row `first` without a read of what they held.
    #[inline(always)]
    fn clear<O: AxisName, W: AxisName, C: M>(
        device: &mut Device,
        output: &mut Rows<O, W, C>,
        first: usize,
        count: usize,
    ) {
        if count > 0 {
            type Row<W, C> = DmTensor<bf16, C, m![1 # 2], m![1 # 256], m![{ Symbol<Run<1>> }, W]>;
            let zero = contramap::<Row<W, C>, { Transport::Direct(Tu::Sub) }, (), _>(
                &mut *device,
                Fill::<0>,
            );
            for row in 0..count {
                let target =
                    view::tile::<m![O], 1, m![O = 1 #{!} O, W], _>(output.view_mut(), first + row);
                // The padding of the one row stays on its own axis, apart from the features.
                let target = view::relabel::<
                    HbmTensorViewMut<_, C, m![{ Symbol<Run<1>> } #{!} O, W]>,
                    _,
                >(target);
                contramap::<_, { Transport::Tdma }, (), _>(device, (zero.view(), target));
            }
        }
    }
}

pub(crate) mod tile {
    //! BF16 projections of rows in HBM, a block of which rests in the register file.
    //!
    //! - Each cluster holds its half of a block of rows, one part of the inputs a slice, while a pass
    //!   of the weight streams past it from data memory.
    //! - The parts' FP32 sums meet in the same command, where each output rounds once. A bias joins
    //!   the sums as an equal share a part.
    //! - A block lands, and the register of the next fills, while the current block contracts.

    use crate::primitives::contract::{LaneMode, Nest};
    use crate::primitives::order::{Packets, Turned};
    use crate::primitives::{Contract, Map, Transport, contract, contramap, map};
    use crate::tensor::scalar::Float;
    use crate::tensor::{dm, hbm, layout, prelude::*, view};
    use std::marker::{ConstParamTy, PhantomData};

    /// The parts of a tile's inputs, the outputs a slice keeps of a row once the parts meet, and the
    /// passes of its weight, by its features in and out and the rows a cluster holds of a block.
    const TILES: [((usize, usize, usize), (usize, usize, usize)); 14] = [
        ((128, 2048, 128), (16, 128, 1)),
        ((2048, 2048, 128), (16, 128, 1)),
        ((2048, 3072, 128), (16, 192, 1)),
        ((2048, 16384, 128), (16, 1024, 1)),
        ((5376, 21504, 128), (64, 448, 3)),
        ((5376, 28672, 128), (64, 448, 4)),
        ((7168, 5376, 128), (128, 336, 1)),
        ((8192, 2048, 128), (64, 128, 1)),
        ((14336, 5376, 128), (128, 168, 2)),
        ((2048, 5120, 64), (8, 160, 1)),
        ((5120, 256, 64), (32, 8, 1)),
        ((5120, 2048, 64), (32, 64, 1)),
        ((5120, 6400, 64), (32, 40, 5)),
        ((6400, 5120, 64), (32, 80, 2)),
    ];

    /// What a tile fixes of its projection.
    #[derive(Clone, Copy, PartialEq, Eq, ConstParamTy)]
    pub(crate) enum Extent {
        /// Input features of a part.
        Input,
        /// Outputs a slice computes in a pass.
        Output,
        /// Outputs of a pass.
        Pass,
        /// Outputs a slice keeps of a row once the parts meet.
        Kept,
        /// Passes of the weight.
        Passes,
    }

    /// The [`Extent`] of the tile from `I` to `O` over rows `R`.
    #[derive(Clone, Debug)]
    pub(crate) struct Tiled<I, O, R, const EXTENT: Extent>(PhantomData<(I, O, R)>);

    impl<I: AxisName, O: AxisName, R: AxisName, const EXTENT: Extent> AxisName
        for Tiled<I, O, R, EXTENT>
    {
        const NAME: Ident = Ident::new("Tiled");
        const SIZE: usize = {
            let half = Block::<R>::SIZE / 2;
            let mut at = 0;
            let (parts, kept, passes) = loop {
                assert!(at < TILES.len(), "no tile of this projection is listed");
                let ((input, output, rows), tile) = TILES[at];
                if input == I::SIZE && output == O::SIZE && rows == half {
                    break tile;
                }
                at += 1;
            };
            let output = parts / (half / 8) * kept;
            match EXTENT {
                Extent::Input => I::SIZE / parts,
                Extent::Output => output,
                Extent::Pass => 256 / parts * output,
                Extent::Kept => kept,
                Extent::Passes => passes,
            }
        };
    }

    /// The rows of a block, both clusters'.
    #[derive(Clone, Debug)]
    pub(crate) struct Block<R>(PhantomData<R>);

    impl<R: AxisName> AxisName for Block<R> {
        const NAME: Ident = Ident::new("Block");
        const SIZE: usize = {
            assert!(R::SIZE.is_multiple_of(128));
            if R::SIZE.is_multiple_of(256) {
                256
            } else {
                128
            }
        };
    }

    /// The blocks of rows `R`.
    #[derive(Clone, Debug)]
    pub(crate) struct Blocks<R>(PhantomData<R>);

    impl<R: AxisName> AxisName for Blocks<R> {
        const NAME: Ident = Ident::new("Blocks");
        const SIZE: usize = R::SIZE / Block::<R>::SIZE;
    }

    type Input<I, O, R> = Symbol<Tiled<I, O, R, { Extent::Input }>>;
    type Output<I, O, R> = Symbol<Tiled<I, O, R, { Extent::Output }>>;
    pub(crate) type Pass<I, O, R> = Symbol<Tiled<I, O, R, { Extent::Pass }>>;
    pub(crate) type Keeps<I, O, R> = Tiled<I, O, R, { Extent::Kept }>;
    type Kept<I, O, R> = Symbol<Keeps<I, O, R>>;
    type B<R> = Symbol<Block<R>>;
    type N<R> = Symbol<Blocks<R>>;
    /// A cluster's rows of a block.
    type Half<R> = m![{ B<R> } % ({ B<R> } / 2)];

    type Cluster<R> = m![{ B<R> } / ({ B<R> } / 2)];
    /// Groups of outputs by the parts of the inputs.
    type Slices<I, O, R> = m![
        O % ({ Pass<I, O, R> }) / ({ Output<I, O, R> }),
        I / ({ Input<I, O, R> })
    ];
    /// The slices once the parts met: the outputs they spread over, then the row groups.
    type Reduced<I, O, R> = m![
        O % ({ Pass<I, O, R> }) / ({ Output<I, O, R> }),
        O % ({ Output<I, O, R> }) / ({ Kept<I, O, R> }),
        { Half<R> } / 8
    ];

    /// A pass of the weight.
    pub(crate) type Slab<I, O, R, C> = DmTensor<
        bf16,
        C,
        Cluster<R>,
        Slices<I, O, R>,
        m![O % ({ Output<I, O, R> }), I % ({ Input<I, O, R> })],
    >;
    /// A block's rows, a copy in every group of outputs, in the order `E` they arrive in.
    pub(crate) type Landed<I, O, R, C, E> = DmTensor<bf16, C, Cluster<R>, Slices<I, O, R>, E>;
    /// A cluster's rows of a block, each in order.
    pub(crate) type Lines<I, O, R> = m![{ Half<R> }, I % ({ Input<I, O, R> })];
    /// The same as features of heads `H`, each over its rows.
    pub(crate) type Columns<I, O, R, H> = m![
        I % ({ Input<I, O, R> }) / ({ Symbol<H> }),
        { Half<R> },
        I % ({ Symbol<H> })
    ];
    /// A cluster's rows of a block, eight a lane group.
    type Register<I, O, R, C> = TrfTensor<
        bf16,
        C,
        Cluster<R>,
        Slices<I, O, R>,
        m![{ B<R> } % 8],
        m![
            I % ({ Input<I, O, R> }) / 4,
            { Half<R> } / 32,
            { B<R> } % 32 / 8,
            I % 4
        ],
    >;
    /// Eight rows of a slice and the outputs it keeps, in the order `E` they leave in.
    pub(crate) type Projected<D, I, O, R, C, E> = DmTensor<D, C, Cluster<R>, Reduced<I, O, R>, E>;
    /// Eight rows, each with its outputs in order.
    pub(crate) type Rows<I, O, R> = m![{ B<R> } % 8, O % ({ Kept<I, O, R> })];
    /// The outputs of eight rows as features of heads `H`, each over its rows.
    pub(crate) type Heads<I, O, R, H> = m![
        O % ({ Kept<I, O, R> }) / ({ Symbol<H> }),
        { B<R> } % 8,
        O % ({ Symbol<H> })
    ];
    /// What a pass adds to each part's sums.
    type Shares<I, O, R, C> =
        VrfTensor<f32, C, Cluster<R>, Slices<I, O, R>, m![{ Places<I, O, R> }, O % 8]>;
    type Places<I, O, R> = m![
        O % ({ Output<I, O, R> }) / ({ Kept<I, O, R> }),
        O % ({ Kept<I, O, R> }) / 8
    ];

    /// Rows of `O` features, head-major as heads of `H` features.
    pub(crate) type Major<D, O, R, H, C> =
        HbmTensor<D, C, m![O / ({ Symbol<H> }), R, O % ({ Symbol<H> })]>;
    type Word<D> = m![{ Symbol<layout::Packet<D>> } / 4];
    /// A pass of the weight against a block's register: eight outputs by four inputs a packet, over
    /// every row group.
    type Loops<D, I, O, R> = Nest<
        Packets<
            m![
                O % ({ Output<I, O, R> }) / 8,
                I % ({ Input<I, O, R> }) / 4,
                O % 8 / 4
            ],
            m![O % 4, I % 4],
            m![O % 4, I % 4],
            m![
                O % ({ Output<I, O, R> }) / 8,
                I % ({ Input<I, O, R> }) / 4
            ],
            m![O % 8, I % 4],
        >,
        Packets<
            m![
                O % ({ Output<I, O, R> }) / 8,
                I % ({ Input<I, O, R> }) / 4,
                { Half<R> } / 8
            ],
            m![O % 8, I % 4],
        >,
        Packets<m![O % ({ Output<I, O, R> }) / 8, { Half<R> } / 8], m![O % 8]>,
        Packets<
            m![{ Places<I, O, R> }, { Half<R> } / 8, O % 8],
            m![{ B<R> } % 8],
            Turned<
                m![O % ({ Kept<I, O, R> }) / ({ Word<D> }), { B<R> } % 8],
                m![O % ({ Word<D> })],
            >,
        >,
    >;

    /// The projection of rows `R` from features `I` to `O`.
    pub(crate) struct Tile<I, O, R>(PhantomData<(I, O, R)>);

    impl<I: AxisName, O: AxisName, R: AxisName> Tile<I, O, R> {
        pub(crate) const PASSES: usize = Tiled::<I, O, R, { Extent::Passes }>::SIZE;

        /// Rows through `weight`, each output rounded once.
        pub(crate) fn project<C: M>(
            device: &mut Device,
            input: &HbmTensor<bf16, C, m![R, I]>,
            weight: &HbmTensor<bf16, C, m![O, I]>,
        ) -> HbmTensor<bf16, C, m![R, O]> {
            let mut output = hbm();
            for pass in 0..Self::PASSES {
                Self::pass(
                    device,
                    (
                        |device: &mut Device, block, landed: &mut Landed<_, _, _, _, _>| {
                            Self::land(device, input, block, landed)
                        },
                        |device: &mut Device| Self::slab(device, weight, pass),
                        |device: &mut Device,
                         slab: &_,
                         register: &_,
                         output: &mut Projected<_, _, _, _, _, _>| {
                            Self::contract(device, slab, register, output)
                        },
                        |device: &mut Device, rows: &_, block| {
                            Self::store(device, rows, &mut output, (block, pass))
                        },
                    ),
                );
            }
            output
        }

        /// Rows through a `weight` whose outputs are three equal parts, a pass each.
        pub(crate) fn split<C: M, W: AxisName>(
            device: &mut Device,
            input: &HbmTensor<bf16, C, m![R, I]>,
            weight: &HbmTensor<bf16, C, m![O, I]>,
        ) -> [HbmTensor<bf16, C, m![R, W]>; 3] {
            const {
                assert!(Self::PASSES == 3 && O::SIZE == 3 * W::SIZE);
                assert!(<Pass<I, O, R> as M>::SIZE == W::SIZE);
            }
            let part = |device: &mut Device, pass| {
                let mut output = hbm::<bf16, C, m![R, W]>();
                Self::pass(
                    device,
                    (
                        |device: &mut Device, block, landed: &mut Landed<_, _, _, _, _>| {
                            Self::land(device, input, block, landed)
                        },
                        |device: &mut Device| Self::slab(device, weight, pass),
                        |device: &mut Device,
                         slab: &_,
                         register: &_,
                         output: &mut Projected<_, _, _, _, _, _>| {
                            Self::contract(device, slab, register, output)
                        },
                        |device: &mut Device,
                         rows: &Projected<bf16, I, O, R, C, Rows<I, O, R>>,
                         block| {
                            let blocks = view::relabel::<
                                HbmTensorViewMut<
                                    _,
                                    C,
                                    m![{ N<R> }, { B<R> }, O % ({ Pass<I, O, R> })],
                                >,
                                _,
                            >(output.view_mut());
                            let target = view::tile::<
                                m![{ N<R> }],
                                1,
                                m![{ N<R> } = 1 #{!} ({ N<R> }), { B<R> }, O % ({ Pass<I, O, R> })],
                                _,
                            >(blocks, block);
                            contramap::<_, { Transport::Tdma }, (), _>(
                                device,
                                (rows.view(), target),
                            );
                        },
                    ),
                );
                output
            };
            [part(device, 0), part(device, 1), part(device, 2)]
        }

        /// Rows through `weight` and `bias`, each sum rounded once to `D`.
        pub(crate) fn affine<D: Float, C: M>(
            device: &mut Device,
            input: &HbmTensor<bf16, C, m![R, I]>,
            weight: &HbmTensor<bf16, C, m![O, I]>,
            bias: &HbmTensor<f32, C, m![O]>,
        ) -> HbmTensor<D, C, m![R, O]> {
            let mut output = hbm();
            for pass in 0..Self::PASSES {
                Self::pass(
                    device,
                    (
                        |device: &mut Device, block, landed: &mut Landed<_, _, _, _, _>| {
                            Self::land(device, input, block, landed)
                        },
                        |device: &mut Device| {
                            let slab = Self::slab(device, weight, pass);
                            (slab, Self::shares(device, bias, pass))
                        },
                        |device: &mut Device,
                         slab: &_,
                         register: &_,
                         output: &mut Projected<_, _, _, _, _, _>| {
                            Self::offset(device, slab, register, output)
                        },
                        |device: &mut Device, rows: &_, block| {
                            Self::store(device, rows, &mut output, (block, pass))
                        },
                    ),
                );
            }
            output
        }

        /// The same from head-major rows.
        pub(crate) fn join<H: AxisName, C: M>(
            device: &mut Device,
            input: &Major<bf16, I, R, H, C>,
            weight: &HbmTensor<bf16, C, m![O, I]>,
            bias: &HbmTensor<f32, C, m![O]>,
        ) -> HbmTensor<bf16, C, m![R, O]> {
            let mut output = hbm();
            for pass in 0..Self::PASSES {
                Self::pass(
                    device,
                    (
                        |device: &mut Device,
                         block,
                         landed: &mut Landed<I, O, R, C, Columns<I, O, R, H>>| {
                            type Blocked<I, R, H> = m![
                                I / ({ Symbol<H> }),
                                { N<R> } = 1 # ({ N<R> }),
                                { B<R> },
                                I % ({ Symbol<H> })
                            ];
                            let blocks = view::relabel::<
                                HbmTensorView<
                                    _,
                                    C,
                                    m![I / ({ Symbol<H> }), { N<R> }, { B<R> }, I % ({ Symbol<H> })],
                                >,
                                _,
                            >(input.view());
                            contramap::<_, { Transport::Tdma }, (), _>(
                                device,
                                (
                                    view::tile::<m![{ N<R> }], 1, Blocked<I, R, H>, _>(blocks, block),
                                    landed.view_mut(),
                                ),
                            );
                        },
                        |device: &mut Device| {
                            let slab = Self::slab(device, weight, pass);
                            (slab, Self::shares(device, bias, pass))
                        },
                        |device: &mut Device,
                         slab: &_,
                         register: &_,
                         output: &mut Projected<_, _, _, _, _, _>| {
                            Self::offset(device, slab, register, output)
                        },
                        |device: &mut Device, rows: &_, block| {
                            Self::store(device, rows, &mut output, (block, pass))
                        },
                    ),
                );
            }
            output
        }

        /// The same into head-major rows.
        pub(crate) fn heads<H: AxisName, C: M>(
            device: &mut Device,
            input: &HbmTensor<bf16, C, m![R, I]>,
            weight: &HbmTensor<bf16, C, m![O, I]>,
            bias: &HbmTensor<f32, C, m![O]>,
        ) -> Major<bf16, O, R, H, C> {
            const { assert!(Self::PASSES == 1, "a pass writes whole heads") };
            let mut output = hbm();
            Self::pass(
                device,
                (
                    |device: &mut Device, block, landed: &mut Landed<_, _, _, _, _>| {
                        Self::land(device, input, block, landed)
                    },
                    |device: &mut Device| {
                        let slab = Self::slab(device, weight, 0);
                        (slab, Self::shares(device, bias, 0))
                    },
                    |device: &mut Device,
                     slab: &_,
                     register: &_,
                     output: &mut Projected<_, _, _, _, _, _>| {
                        Self::offset(device, slab, register, output)
                    },
                    |device: &mut Device,
                     rows: &Projected<bf16, I, O, R, C, Heads<I, O, R, H>>,
                     block| {
                        type Blocked<O, R, H> = m![
                            O / ({ Symbol<H> }),
                            { N<R> } = 1 #{!} ({ N<R> }),
                            { B<R> },
                            O % ({ Symbol<H> })
                        ];
                        let blocks = view::relabel::<
                            HbmTensorViewMut<
                                _,
                                C,
                                m![O / ({ Symbol<H> }), { N<R> }, { B<R> }, O % ({ Symbol<H> })],
                            >,
                            _,
                        >(output.view_mut());
                        contramap::<_, { Transport::Tdma }, (), _>(
                            device,
                            (
                                rows.view(),
                                view::tile::<m![{ N<R> }], 1, Blocked<O, R, H>, _>(blocks, block),
                            ),
                        );
                    },
                ),
            );
            output
        }

        /// A pass of the weight over every block: `land` writes a block's rows, `weights` lands the
        /// pass, and `store` takes what `contract` makes of a block.
        fn pass<C: M, D: Float, LE: M, RE: M, W>(
            device: &mut Device,
            (land, weights, contract, mut store): (
                impl Fn(&mut Device, usize, &mut Landed<I, O, R, C, LE>),
                impl FnOnce(&mut Device) -> W,
                impl Fn(&mut Device, &W, &Register<I, O, R, C>, &mut Projected<D, I, O, R, C, RE>),
                impl FnMut(&mut Device, &Projected<D, I, O, R, C, RE>, usize),
            ),
        ) {
            let blocks = Blocks::<R>::SIZE;
            const { assert!(Blocks::<R>::SIZE.is_multiple_of(2)) };
            let (mut first, mut second) = (dm(), dm());
            // Two results, so that a block contracts while the block before it is stored.
            let (mut even, mut odd) = (dm(), dm());
            // The first rows land ahead of the weight, which the first contraction waits for anyway.
            land(device, 0, &mut first);
            land(device, 1, &mut second);
            let weights = weights(device);
            for pair in 0..blocks / 2 {
                let block = 2 * pair;
                let register = Self::fill(device, &first);
                contract(device, &weights, &register, &mut even);
                let next = Self::fill(device, &second);
                land(device, (block + 2).min(blocks - 1), &mut first);
                store(device, &even, block);
                contract(device, &weights, &next, &mut odd);
                land(device, (block + 3).min(blocks - 1), &mut second);
                store(device, &odd, block + 1);
            }
        }

        /// [`Self::pass`] over the first `blocks` blocks, where `contract` may keep a
        /// scratch of its own beside the weights.
        pub(crate) fn prefix<C: M, LE: M, RE: M, W>(
            device: &mut Device,
            blocks: usize,
            (land, weights, mut contract, mut store): (
                impl Fn(&mut Device, usize, &mut Landed<I, O, R, C, LE>),
                impl FnOnce(&mut Device) -> W,
                impl FnMut(
                    &mut Device,
                    &mut W,
                    &Register<I, O, R, C>,
                    &mut Projected<bf16, I, O, R, C, RE>,
                ),
                impl FnMut(&mut Device, &Projected<bf16, I, O, R, C, RE>, usize),
            ),
        ) {
            if blocks == 0 {
                return;
            }
            let (mut first, mut second) = (dm(), dm());
            land(device, 0, &mut first);
            let mut weights = weights(device);
            if blocks > 1 {
                land(device, 1, &mut second);
            }
            let (mut even, mut odd) = (dm(), dm());
            let last = blocks - 1;
            let register = Self::fill(device, &first);
            contract(device, &mut weights, &register, &mut even);
            land(device, 2.min(last), &mut first);
            // Each buffer keeps its role through the loop; the parity of the count chooses only the
            // last stores.
            for pair in 0..last / 2 {
                let at = 2 * pair + 1;
                let register = Self::fill(device, &second);
                contract(device, &mut weights, &register, &mut odd);
                land(device, (at + 2).min(last), &mut second);
                store(device, &even, at - 1);
                let register = Self::fill(device, &first);
                contract(device, &mut weights, &register, &mut even);
                land(device, (at + 3).min(last), &mut first);
                store(device, &odd, at);
            }
            if blocks.is_multiple_of(2) {
                let register = Self::fill(device, &second);
                contract(device, &mut weights, &register, &mut odd);
                store(device, &even, last - 1);
                store(device, &odd, last);
            } else {
                store(device, &even, last);
            }
        }

        fn fill<C: M, E: M>(
            device: &mut Device,
            landed: &Landed<I, O, R, C, E>,
        ) -> Register<I, O, R, C> {
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                landed.view(),
            )
        }

        fn land<C: M>(
            device: &mut Device,
            input: &HbmTensor<bf16, C, m![R, I]>,
            block: usize,
            landed: &mut Landed<I, O, R, C, Lines<I, O, R>>,
        ) {
            let blocks =
                view::relabel::<HbmTensorView<_, C, m![{ N<R> }, { B<R> }, I]>, _>(input.view());
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<m![{ N<R> }], 1, m![{ N<R> } = 1 # ({ N<R> }), { B<R> }, I], _>(
                        blocks, block,
                    ),
                    landed.view_mut(),
                ),
            );
        }

        /// Pass `pass` of `weight`.
        pub(crate) fn slab<C: M>(
            device: &mut Device,
            weight: &HbmTensor<bf16, C, m![O, I]>,
            pass: usize,
        ) -> Slab<I, O, R, C> {
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<m![O / ({ Pass<I, O, R> })], 1, m![O % ({ Pass<I, O, R> }) # O, I], _>(
                    weight.view(),
                    pass,
                ),
            )
        }

        /// A part's share of the bias of pass `pass`, which is exact: a power of two divides it.
        fn shares<C: M>(
            device: &mut Device,
            bias: &HbmTensor<f32, C, m![O]>,
            pass: usize,
        ) -> Shares<I, O, R, C> {
            let bias = contramap::<
                DmTensor<f32, C, Cluster<R>, Slices<I, O, R>, m![O % ({ Output<I, O, R> })]>,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                view::tile::<m![O / ({ Pass<I, O, R> })], 1, m![O % ({ Pass<I, O, R> }) # O], _>(
                    bias.view(),
                    pass,
                ),
            );
            map(
                device,
                Map::<VrfTensor<f32, _, _, _, _>, Packets<Places<I, O, R>, m![O % 8]>>::fours(
                    |x| x.mul(const { <Input<I, O, R> as M>::SIZE as f32 / I::SIZE as f32 }),
                ),
                bias.view(),
            )
        }

        /// A block against a pass of the weight, the parts' sums rounded where they meet.
        pub(crate) fn contract<C: M, D: Float, E: M>(
            device: &mut Device,
            slab: &Slab<I, O, R, C>,
            register: &Register<I, O, R, C>,
            output: &mut Projected<D, I, O, R, C, E>,
        ) {
            contract(
                device,
                Contract::<
                    DmTensor<D, C, Cluster<R>, Reduced<I, O, R>, m![1]>,
                    { Transport::Direct(Tu::Main) },
                    Loops<D, I, O, R>,
                >::then(LaneMode::Interleaved, |x| {
                    x.reduce_slices::<{ ReduceOp::Sum }, _, m![O % ({ Kept<I, O, R> }) / 8, O % 8]>(
                    )
                }),
                (slab.view(), register, output.view_mut()),
            );
        }

        /// The same with each part's share of a bias.
        fn offset<C: M, D: Float, E: M>(
            device: &mut Device,
            (slab, shares): &(Slab<I, O, R, C>, Shares<I, O, R, C>),
            register: &Register<I, O, R, C>,
            output: &mut Projected<D, I, O, R, C, E>,
        ) {
            contract(
                device,
                Contract::<
                    DmTensor<D, C, Cluster<R>, Reduced<I, O, R>, m![1]>,
                    { Transport::Direct(Tu::Main) },
                    Loops<D, I, O, R>,
                >::then(LaneMode::Interleaved, |x| {
                    x.plain()
                        .plus(shares)
                        .reduce_slices::<{ ReduceOp::Sum }, _, m![O % ({ Kept<I, O, R> }) / 8, O % 8]>()
                }),
                (slab.view(), register, output.view_mut()),
            );
        }

        fn store<C: M, D: MaterializableScalar>(
            device: &mut Device,
            rows: &Projected<D, I, O, R, C, Rows<I, O, R>>,
            output: &mut HbmTensor<D, C, m![R, O]>,
            (block, pass): (usize, usize),
        ) {
            type Target<I, O, R> = m![
                { N<R> } = 1 #{!} ({ N<R> }),
                { B<R> },
                O / ({ Pass<I, O, R> }) = 1 #{!} (O / ({ Pass<I, O, R> })),
                O % ({ Pass<I, O, R> })
            ];
            let blocks = view::relabel::<HbmTensorViewMut<_, C, m![{ N<R> }, { B<R> }, O]>, _>(
                output.view_mut(),
            );
            let block =
                view::tile::<m![{ N<R> }], 1, m![{ N<R> } = 1 #{!} ({ N<R> }), { B<R> }, O], _>(
                    blocks, block,
                );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows.view(),
                    view::tile::<m![O / ({ Pass<I, O, R> })], 1, Target<I, O, R>, _>(block, pass),
                ),
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::functional::normalization::tests::random;
        use crate::tests::DEVICE;
        use furiosa_opt_std::runtime::launch;

        axes![
            Lines = 512,
            Source = 2048,
            Narrow = 2048,
            Wide = 5376,
            Joint = 21504,
            Deep = 14336,
            Third = 7168
        ];

        #[device(chip = 1)]
        fn project_rows(
            device: &mut Device,
            input: &HbmTensor<bf16, m![1], m![Lines, Deep]>,
            weight: &HbmTensor<bf16, m![1], m![Wide, Deep]>,
        ) -> HbmTensor<bf16, m![1], m![Lines, Wide]> {
            Tile::<Deep, Wide, Lines>::project(device, input, weight)
        }

        type Part = HbmTensor<bf16, m![1], m![Lines, Third]>;

        #[device(chip = 1)]
        fn split_rows(
            device: &mut Device,
            input: &HbmTensor<bf16, m![1], m![Lines, Wide]>,
            weight: &HbmTensor<bf16, m![1], m![Joint, Wide]>,
        ) -> (Part, Part, Part) {
            let [first, second, third] = Tile::<Wide, Joint, Lines>::split(device, input, weight);
            (first, second, third)
        }

        #[device(chip = 1)]
        fn offset_rows(
            device: &mut Device,
            input: &HbmTensor<bf16, m![1], m![Lines, Source]>,
            weight: &HbmTensor<bf16, m![1], m![Narrow, Source]>,
            bias: &HbmTensor<f32, m![1], m![Narrow]>,
        ) -> HbmTensor<f32, m![1], m![Lines, Narrow]> {
            Tile::<Source, Narrow, Lines>::affine(device, input, weight, bias)
        }

        async fn place<E: M + Cells>(
            device: &mut Device,
            values: &[bf16],
        ) -> HbmTensor<bf16, m![1], E> {
            let values = HostTensor::<bf16, E>::from_vec(values.to_vec());
            values.to_hbm(&mut device.pdma).await.unwrap()
        }

        /// Checks a stride of rows and columns of `got`, whose first column is the weight's `first`,
        /// against the FP64 product plus `bias`.
        fn check(
            (input, weight, width): (&[bf16], &[bf16], usize),
            bias: impl Fn(usize) -> f32,
            (got, first): (&[f32], usize),
        ) {
            let outputs = got.len() / Lines::SIZE;
            for row in (0..Lines::SIZE).step_by(37) {
                for column in (0..outputs).step_by(41) {
                    let weight = &weight[(first + column) * width..][..width];
                    let product: f64 = (input[row * width..][..width].iter().zip(weight))
                        .map(|(x, w)| f64::from(x.to_f32()) * f64::from(w.to_f32()))
                        .sum();
                    let want = product + f64::from(bias(column));
                    let found = f64::from(got[row * outputs + column]);
                    assert!(
                        (found - want).abs() <= want.abs() / 256.0 + 0.01,
                        "row {row} column {}: {found} vs {want}",
                        first + column
                    );
                }
            }
        }

        /// A weight of two passes, one of a pass an output, and one with a bias give the product.
        #[tokio::test(flavor = "current_thread")]
        async fn rows_project_as_the_product() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let device = &mut device;
            let widened = |values: Vec<bf16>| values.iter().map(|v| v.to_f32()).collect::<Vec<_>>();

            let input = random(Lines::SIZE * Deep::SIZE, 1);
            let weight = random(Wide::SIZE * Deep::SIZE, 2);
            let rows = place::<m![Lines, Deep]>(device, &input).await;
            let operands = (rows, place::<m![Wide, Deep]>(device, &weight).await);
            let got = launch(project_rows, (&mut *device, &operands.0, &operands.1));
            let got = got.await.unwrap();
            let got = got
                .to_host::<m![Lines, Wide]>(&mut device.pdma)
                .await
                .unwrap();
            let got = widened(got.into_vec());
            check((&input, &weight, Deep::SIZE), |_| 0.0, (&got, 0));

            let input = random(Lines::SIZE * Wide::SIZE, 3);
            let weight = random(Joint::SIZE * Wide::SIZE, 4);
            let rows = place::<m![Lines, Wide]>(device, &input).await;
            let operands = (rows, place::<m![Joint, Wide]>(device, &weight).await);
            let parts = launch(split_rows, (&mut *device, &operands.0, &operands.1));
            let (first, second, third) = parts.await.unwrap();
            for (part, got) in [first, second, third].into_iter().enumerate() {
                let got = got
                    .to_host::<m![Lines, Third]>(&mut device.pdma)
                    .await
                    .unwrap();
                let got = widened(got.into_vec());
                check(
                    (&input, &weight, Wide::SIZE),
                    |_| 0.0,
                    (&got, part * Third::SIZE),
                );
            }

            let input = random(Lines::SIZE * Source::SIZE, 5);
            let weight = random(Narrow::SIZE * Source::SIZE, 6);
            let bias = |column: usize| (column % 13) as f32 * 0.37 - 2.0;
            let rows = place::<m![Lines, Source]>(device, &input).await;
            let operands = (rows, place::<m![Narrow, Source]>(device, &weight).await);
            let offsets = (0..Narrow::SIZE).map(bias).collect::<Vec<_>>();
            let offsets = HostTensor::<f32, m![Narrow]>::from_vec(offsets);
            let offsets = offsets.to_hbm(&mut device.pdma).await.unwrap();
            let got = launch(
                offset_rows,
                (&mut *device, &operands.0, &operands.1, &offsets),
            );
            let got = got.await.unwrap();
            let got = got
                .to_host::<m![Lines, Narrow]>(&mut device.pdma)
                .await
                .unwrap();
            check((&input, &weight, Source::SIZE), bias, (&got.into_vec(), 0));
        }
    }
}

pub(crate) mod span {
    //! Bidirectional softmax attention of 2,048 rows over as many keys, which rest in the tensor
    //! register files while the queries stream past them.
    //!
    //! - A cluster attends the heads whose queries fill its 256 slices at once; the clusters take
    //!   their own. Groups of query rows go by 32 key slices of 64 keys.
    //! - The values carry 16 channels of the keys' visibility after a head's own, so one product holds
    //!   a row's weighted values and its mass, summed onto the slice that holds the row.
    //! - Scores round to BF16 before they are scaled; the maximum and the products are FP32.

    use crate::primitives::contract::{LaneMode, Nest};
    use crate::primitives::contramap::{Columns, SwitchConfig};
    use crate::primitives::order::{Lanes as _, Narrowed, Packets, Routed, Turned};
    use crate::primitives::reduce::Along;
    use crate::primitives::{
        Contract, Reduce, Transport, ZipWith, contract, contramap, reduce, zip_with,
    };
    use crate::tensor::{dm, hbm, prelude::*, view};
    use std::marker::PhantomData;

    axes![Rows = 2048, Key = 2048, Duo = 2];

    /// Heads of `H` features that a cluster attends at once.
    #[derive(Clone, Debug)]
    pub(crate) struct Share<H>(PhantomData<H>);

    impl<H: AxisName> AxisName for Share<H> {
        const NAME: Ident = Ident::new("Share");
        const SIZE: usize = 256 / H::SIZE;
    }

    /// Query rows a slice holds, 4 KiB of them.
    #[derive(Clone, Debug)]
    pub(crate) struct Own<H>(PhantomData<H>);

    impl<H: AxisName> AxisName for Own<H> {
        const NAME: Ident = Ident::new("Own");
        const SIZE: usize = 2048 / H::SIZE;
    }

    /// Query rows that stream past the same copy of the keys.
    #[derive(Clone, Debug)]
    pub(crate) struct Group<H>(PhantomData<H>);

    impl<H: AxisName> AxisName for Group<H> {
        const NAME: Ident = Ident::new("Group");
        const SIZE: usize = 32 * Own::<H>::SIZE;
    }

    /// A head's features, then its mass.
    #[derive(Clone, Debug)]
    pub(crate) struct Channel<H>(PhantomData<H>);

    impl<H: AxisName> AxisName for Channel<H> {
        const NAME: Ident = Ident::new("Channel");
        const SIZE: usize = H::SIZE + 16;
    }

    /// How many times `W` features fill both clusters with heads of `H`.
    #[derive(Clone, Debug)]
    pub(crate) struct Trips<W, H>(PhantomData<(W, H)>);

    impl<W: AxisName, H: AxisName> AxisName for Trips<W, H> {
        const NAME: Ident = Ident::new("Trips");
        const SIZE: usize = {
            let trip = Duo::SIZE * Share::<H>::SIZE * H::SIZE;
            assert!(W::SIZE.is_multiple_of(trip));
            W::SIZE / trip
        };
    }

    /// One for a visible key and zero for an absent one, whose rows may hold any finite values.
    pub type Visible<C> = HbmTensor<bf16, C, m![Key]>;
    /// Rows of `W` features, head-major.
    pub(crate) type Major<W, H, C> = super::tile::Major<bf16, W, Rows, H, C>;

    type T<W, H> = Symbol<Trips<W, H>>;
    type S<H> = Symbol<Share<H>>;
    type G<H> = Symbol<Group<H>>;
    type N<H> = Symbol<Own<H>>;
    type F<H> = Symbol<Channel<H>>;
    /// A group's rows, and a slice's of them.
    type Grouped<H> = m![Rows % ({ G<H> })];
    type Owned<H> = m![Rows % ({ N<H> })];

    /// A trip's heads in both clusters.
    type Heads<H> = m![Duo, { S<H> }];
    type KeySlices<H> = m![{ S<H> }, Rows / ({ G<H> }), Key / 64];
    type RowSlices<H> = m![{ S<H> }, Rows / ({ G<H> }), { Grouped<H> } / ({ N<H> })];
    type Agreed<H> = m![{ S<H> }, Rows / ({ G<H> }), 32];

    type Queries<H, C> = DmTensor<bf16, C, m![Duo], RowSlices<H>, m![{ Owned<H> }, H]>;
    type Keys<H, C> = DmTensor<bf16, C, m![Duo], KeySlices<H>, m![Key % 64, H]>;
    type Seen<H, C> = DmTensor<bf16, C, m![Duo], KeySlices<H>, m![Key % 64]>;
    type Values<H, C> = DmTensor<bf16, C, m![Duo], KeySlices<H>, m![{ F<H> }, Key % 64]>;
    type Scores<H, C> = DmTensor<bf16, C, m![Duo], KeySlices<H>, m![{ Grouped<H> }, Key % 64]>;
    type KeyRegister<H, C> = TrfTensor<
        bf16,
        C,
        m![Duo],
        KeySlices<H>,
        m![Key % 8],
        m![Key % 64 / 16, H / 16, Key % 16 / 8, H % 16],
    >;
    type ValueRegister<H, C> = TrfTensor<
        bf16,
        C,
        m![Duo],
        KeySlices<H>,
        m![{ F<H> } % 8],
        m![{ F<H> } / 16, Key % 64 / 16, { F<H> } % 16 / 8, Key % 16],
    >;
    type Sums<H, C> = DmTensor<f32, C, m![Duo], RowSlices<H>, m![{ Owned<H> }, { F<H> }]>;
    type Attended<H, C> = Queries<H, C>;

    /// Attention over heads of `H` features, `WIDTH` of them, whose scores are times `scale`.
    pub(crate) struct Attend<H, const WIDTH: usize> {
        pub(crate) scale: f32,
        pub(crate) heads: PhantomData<H>,
    }

    impl<H: AxisName, const WIDTH: usize> Attend<H, WIDTH> {
        pub(crate) const fn new(scale: f32) -> Self {
            assert!(H::SIZE == WIDTH);
            Self {
                scale,
                heads: PhantomData,
            }
        }

        /// The attended rows of head-major queries, keys and values.
        pub(crate) fn major<W: AxisName, C: M>(
            &self,
            device: &mut Device,
            [query, key, value]: [&Major<W, H, C>; 3],
            visible: &Visible<C>,
        ) -> Major<W, H, C> {
            type Trip<W, H, R> = m![{ T<W, H> } = 1 # ({ T<W, H> }), { Heads<H> }, { R }, H];
            let mut output = hbm::<bf16, C, m![{ T<W, H> }, { Heads<H> }, Rows, H]>();
            let keys = |device: &mut Device, rows: &Major<W, H, C>, trip: usize| -> Keys<H, C> {
                let rows = view::relabel::<
                    HbmTensorView<_, C, m![{ T<W, H> }, { Heads<H> }, Key, H]>,
                    _,
                >(rows.view());
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    view::tile::<m![{ T<W, H> }], 1, Trip<W, H, m![Key]>, _>(rows, trip),
                )
            };
            self.run(
                device,
                Trips::<W, H>::SIZE,
                visible,
                (
                    |device: &mut Device, trip| {
                        let rows = view::relabel::<
                            HbmTensorView<_, C, m![{ T<W, H> }, { Heads<H> }, Rows, H]>,
                            _,
                        >(query.view());
                        contramap::<Queries<H, C>, { Transport::Tdma }, (), _>(
                            device,
                            view::tile::<m![{ T<W, H> }], 1, Trip<W, H, m![Rows]>, _>(rows, trip),
                        )
                    },
                    |device: &mut Device, trip| keys(device, key, trip),
                    |device: &mut Device, trip| keys(device, value, trip),
                    |device: &mut Device, rows: &Attended<H, C>, trip| {
                        let target = view::tile::<
                            m![{ T<W, H> }],
                            1,
                            m![{ T<W, H> } = 1 #{!} ({ T<W, H> }), { Heads<H> }, Rows, H],
                            _,
                        >(output.view_mut(), trip);
                        contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), target));
                    },
                ),
            );
            view::relabel(output)
        }

        /// The attended rows of queries, keys and values that hold a row's heads in order.
        pub(crate) fn rows<R: AxisName, W: AxisName, C: M>(
            &self,
            device: &mut Device,
            [query, key, value]: [&HbmTensor<bf16, C, m![R, W]>; 3],
            visible: &Visible<C>,
        ) -> HbmTensor<bf16, C, m![R, W]> {
            type Trip<W, H, R> = m![{ R }, { T<W, H> } = 1 # ({ T<W, H> }), { Heads<H> }, H];
            let mut output = hbm::<bf16, C, m![Rows, { T<W, H> }, { Heads<H> }, H]>();
            let keys = |device: &mut Device,
                        rows: &HbmTensor<bf16, C, m![R, W]>,
                        trip: usize|
             -> Keys<H, C> {
                let rows = view::relabel::<
                    HbmTensorView<_, C, m![Key, { T<W, H> }, { Heads<H> }, H]>,
                    _,
                >(rows.view());
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    view::tile::<m![{ T<W, H> }], 1, Trip<W, H, m![Key]>, _>(rows, trip),
                )
            };
            self.run(
                device,
                Trips::<W, H>::SIZE,
                visible,
                (
                    |device: &mut Device, trip| {
                        let rows = view::relabel::<
                            HbmTensorView<_, C, m![Rows, { T<W, H> }, { Heads<H> }, H]>,
                            _,
                        >(query.view());
                        contramap::<Queries<H, C>, { Transport::Tdma }, (), _>(
                            device,
                            view::tile::<m![{ T<W, H> }], 1, Trip<W, H, m![Rows]>, _>(rows, trip),
                        )
                    },
                    |device: &mut Device, trip| keys(device, key, trip),
                    |device: &mut Device, trip| keys(device, value, trip),
                    |device: &mut Device, rows: &Attended<H, C>, trip| {
                        let target = view::tile::<
                            m![{ T<W, H> }],
                            1,
                            m![Rows, { T<W, H> } = 1 #{!} ({ T<W, H> }), { Heads<H> }, H],
                            _,
                        >(output.view_mut(), trip);
                        contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), target));
                    },
                ),
            );
            view::relabel(output)
        }

        /// `trips` times the heads of both clusters. A trip weighs its values while the next one's
        /// keys are scored and its values staged.
        fn run<C: M>(
            &self,
            device: &mut Device,
            trips: usize,
            visible: &Visible<C>,
            (query, key, value, mut store): (
                impl Fn(&mut Device, usize) -> Queries<H, C>,
                impl Fn(&mut Device, usize) -> Keys<H, C>,
                impl Fn(&mut Device, usize) -> Keys<H, C>,
                impl FnMut(&mut Device, &Attended<H, C>, usize),
            ),
        ) {
            let seen = contramap::<Seen<H, C>, { Transport::Tdma }, (), _>(device, visible);
            let land = |device: &mut Device, trip: usize| {
                let (query, key) = (query(device, trip), key(device, trip));
                let value = value(device, trip);
                (Self::score(device, &query, &key), value)
            };
            let mut values: Values<H, C> = dm();
            let (mut scores, first) = land(device, 0);
            Self::stage(device, &first, &seen, &mut values);
            drop(first);
            #[unroll]
            for trip in 0..trips - 1 {
                let (next, value) = land(device, trip + 1);
                let sums = self.weigh(device, &scores, &values);
                Self::stage(device, &value, &seen, &mut values);
                let rows = Self::average(device, &sums);
                store(device, &rows, trip);
                scores = next;
            }
            let sums = self.weigh(device, &scores, &values);
            let rows = Self::average(device, &sums);
            store(device, &rows, trips - 1);
        }

        /// Every row of a group against every key of a slice: a query streams from the slice that
        /// holds it past the group's 32 key slices.
        fn score<C: M>(
            device: &mut Device,
            query: &Queries<H, C>,
            key: &Keys<H, C>,
        ) -> Scores<H, C> {
            type Stream<H> = m![
                { Owned<H> } / 2,
                Key % 64 / 16,
                { Grouped<H> } / ({ N<H> }),
                H / 16
            ];
            type Sums<H> = m![
                { Owned<H> } / 2,
                Key % 64 / 16,
                { Grouped<H> } / ({ N<H> }),
                Key % 16 / 8
            ];
            let register = contramap::<
                KeyRegister<H, C>,
                { Transport::Direct(Tu::Main) },
                Packets<m![Key % 8, Key % 64 / 16, H / 16, Key % 16 / 8], m![H % 16]>,
                _,
            >(device, key.view());
            contract(
                device,
                Contract::<
                    Scores<H, C>,
                    { Transport::Switch(Tu::Main) },
                    Nest<
                        Routed<
                            Stream<H>,
                            Packets<
                                m![{ Stream<H> }, Rows % 2],
                                m![H % 16],
                                m![H % 16],
                                m![{ Owned<H> } / 2, Key % 64 / 16, H / 16],
                                m![Rows % 2, H % 16],
                            >,
                        >,
                        Packets<m![{ Stream<H> }, Key % 16 / 8], m![Rows % 2, H % 16]>,
                        Packets<Sums<H>, m![Rows % 2]>,
                        Packets<m![{ Sums<H> }, Rows % 2], m![Key % 8], Narrowed<m![Key % 8]>>,
                    >,
                >::new(LaneMode::Interleaved),
                (
                    (
                        query.view(),
                        SwitchConfig::Broadcast01 {
                            slice1: 32,
                            slice0: 1,
                            time0: H::SIZE / 16,
                        },
                    ),
                    &register,
                    (),
                ),
            )
        }

        /// `value` channel-major with every absent key's values cleared, and the keys' visibility in
        /// the channels of the mass.
        fn stage<C: M>(
            device: &mut Device,
            value: &Keys<H, C>,
            seen: &Seen<H, C>,
            values: &mut Values<H, C>,
        ) {
            let keep: VrfTensor<f32, C, m![Duo], KeySlices<H>, m![Key % 64]> =
                contramap::<
                    VrfTensor<_, _, _, _, _>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<
                        m![Key % 64 / 8],
                        m![Key % 8],
                        m![Key % 8],
                        m![Key % 64 / 16],
                        m![Key % 16],
                    >,
                    _,
                >(device, seen.view());
            let kept: Keys<H, C> = zip_with(
                device,
                ZipWith::<DmTensor<bf16, _, _, _, _>, (), { Tu::Sub }>::on(|x, keep| x.mul(keep)),
                (value.view(), &keep),
            );
            let features = view::tile::<
                m![{ F<H> }],
                WIDTH,
                m![{ F<H> } = { WIDTH } #{!} ({ F<H> }), Key % 64],
                _,
            >(values.view_mut(), 0);
            let features = view::relabel::<
                DmTensorViewMut<_, C, m![Duo], KeySlices<H>, m![H #{!} ({ F<H> }), Key % 64]>,
                _,
            >(features);
            contramap::<
                DmTensor<_, _, _, _, m![H, Key % 64]>,
                { Transport::Te(Tu::Sub) },
                Columns<bf16, m![1], m![H], m![Key % 64]>,
                _,
            >(device, (kept.view(), features));
            let mass = view::tile::<m![{ F<H> }], 16, m![{ F<H> } = 16 #{!} ({ F<H> }), Key % 64], _>(
                values.view_mut(),
                WIDTH,
            );
            let mass = view::relabel::<
                DmTensorViewMut<_, C, m![Duo], KeySlices<H>, m![[16] #{!} ({ F<H> }), Key % 64]>,
                _,
            >(mass);
            contramap::<
                DmTensor<bf16, C, m![Duo], KeySlices<H>, m![[16], Key % 64]>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![16, Key % 64 / 16], m![Key % 16]>,
                _,
            >(device, (seen.view(), mass));
        }

        /// The values weighted by `exp(scale * (score - peak))`, `peak` a row's largest score.
        fn weigh<C: M>(
            &self,
            device: &mut Device,
            scores: &Scores<H, C>,
            values: &Values<H, C>,
        ) -> Sums<H, C> {
            let scale = self.scale;
            let peak = reduce(
                device,
                Reduce::<
                    { ReduceOp::Max },
                    DmTensor<f32, C, m![Duo], KeySlices<H>, Grouped<H>>,
                    Along<
                        Key,
                        Packets<
                            m![{ Grouped<H> }, Key % 64 / 8],
                            m![Key % 8],
                            m![Key % 8],
                            m![{ Grouped<H> }, Key % 64 / 16],
                            m![Key % 16],
                        >,
                        Grouped<H>,
                        Turned<m![{ Grouped<H> } / 2], m![Rows % 2]>,
                    >,
                    { Tu::Sub },
                >::on(|x| x.fours(), |m| m.pad()),
                scores.view(),
            );
            let peak: DmTensor<f32, C, m![Duo], Agreed<H>, Grouped<H>> = reduce(
                device,
                Reduce::<
                    { ReduceOp::Max },
                    DmTensor<f32, _, _, _, _>,
                    reduce::Slices<Packets<m![{ Grouped<H> } / 8], m![Rows % 8]>>,
                    { Tu::Sub },
                >::after(|x| x.fp(|x| x.mul(scale))),
                peak.view(),
            );
            let peak: VrfTensor<f32, C, m![Duo], Agreed<H>, Grouped<H>> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    peak.view(),
                );
            // Every key slice of a group holds its rows' peaks.
            let peak: VrfTensor<f32, C, m![Duo], KeySlices<H>, Grouped<H>> = view::relabel(peak);
            let weights: Scores<H, C> = zip_with(
                device,
                ZipWith::<DmTensor<bf16, _, _, _, _>, (), { Tu::Sub }>::on(
                    |x, (peak, scale): (_, f32)| x.mul_add(-scale, peak).neg_exp(),
                ),
                (scores.view(), (&peak, scale)),
            );
            let register = contramap::<
                ValueRegister<H, C>,
                { Transport::Direct(Tu::Main) },
                Packets<
                    m![{ F<H> } % 8, { F<H> } / 16, Key % 64 / 16, { F<H> } % 16 / 8],
                    m![Key % 16],
                >,
                _,
            >(device, values.view());
            type Stream<H> = m![
                { Owned<H> } / 2,
                { F<H> } / 16,
                { Grouped<H> } / ({ N<H> }),
                Key % 64 / 16
            ];
            type Folded<H> = m![
                { Owned<H> } / 2,
                { F<H> } / 16,
                { Grouped<H> } / ({ N<H> }),
                { F<H> } % 16 / 8
            ];
            let mut sums: Sums<H, C> = dm();
            contract(
                device,
                Contract::<
                    DmTensor<f32, _, _, RowSlices<H>, m![1]>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<
                            m![{ Stream<H> }, Rows % 2],
                            m![Key % 16],
                            m![Key % 16],
                            Stream<H>,
                            m![Rows % 2, Key % 16],
                        >,
                        Packets<m![{ Stream<H> }, { F<H> } % 16 / 8], m![Rows % 2, Key % 16]>,
                        Packets<Folded<H>, m![Rows % 2]>,
                        Packets<m![{ Folded<H> }, Rows % 2], m![{ F<H> } % 8]>,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.reduce_slices::<{ ReduceOp::Sum }, _, m![
                        { Owned<H> } / 2,
                        { F<H> } / 16,
                        { F<H> } % 16 / 8,
                        Rows % 2
                    ]>()
                }),
                (weights.view(), &register, sums.view_mut()),
            );
            sums
        }

        /// Every row's weighted values over its mass.
        fn average<C: M>(device: &mut Device, sums: &Sums<H, C>) -> Attended<H, C> {
            let mass = view::tile::<m![{ F<H> }], 8, m![{ Owned<H> }, { F<H> } = 8 # ({ F<H> })], _>(
                sums.view(),
                WIDTH,
            );
            let mass = view::relabel::<
                DmTensorView<_, C, m![Duo], RowSlices<H>, m![{ Owned<H> }, [1 # 8] # ({ F<H> })]>,
                _,
            >(mass);
            let mass: VrfTensor<f32, C, m![Duo], RowSlices<H>, m![{ Owned<H> }, 1 # 8]> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, mass,
                );
            let values = view::tile::<
                m![{ F<H> }],
                WIDTH,
                m![{ Owned<H> }, { F<H> } = { WIDTH } # ({ F<H> })],
                _,
            >(sums.view(), 0);
            let values = view::relabel::<
                DmTensorView<_, C, m![Duo], RowSlices<H>, m![{ Owned<H> }, H # ({ F<H> })]>,
                _,
            >(values);
            zip_with(
                device,
                ZipWith::<DmTensor<bf16, _, _, _, _>>::on(|x, mass| x.div(mass)),
                (values, &mass),
            )
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::functional::normalization::tests::random;
        use crate::tests::DEVICE;
        use furiosa_opt_std::runtime::launch;

        axes![Narrow = 64, Wide = 128, Width = 512];

        #[device(chip = 1)]
        fn attend_major(
            device: &mut Device,
            rows: &[Major<Width, Narrow, m![1]>; 3],
            visible: &Visible<m![1]>,
        ) -> Major<Width, Narrow, m![1]> {
            let [query, key, value] = rows;
            Attend::<Narrow, { Narrow::SIZE }>::new(0.125).major(
                device,
                [query, key, value],
                visible,
            )
        }

        #[device(chip = 1)]
        fn attend_rows(
            device: &mut Device,
            rows: &[HbmTensor<bf16, m![1], m![Rows, Width]>; 3],
            visible: &Visible<m![1]>,
        ) -> HbmTensor<bf16, m![1], m![Rows, Width]> {
            let [query, key, value] = rows;
            Attend::<Wide, { Wide::SIZE }>::new(0.125).rows(device, [query, key, value], visible)
        }

        /// The queries, keys and values of token-major rows, absent keys four times larger so that a
        /// leak shows, and the keys' visibility.
        const LIVE: usize = 1797;
        fn tokens() -> [Vec<bf16>; 3] {
            [(1, 8.0, 1.0), (2, 1.0, 4.0), (3, 1.0, 4.0)].map(|(seed, gain, absent)| {
                let rows = random(Rows::SIZE * Width::SIZE, 0x9e37_79b9_7f4a_7c15 * seed);
                let scaled = rows.into_iter().enumerate().map(|(at, x)| {
                    let absent = if at / Width::SIZE >= LIVE {
                        absent
                    } else {
                        1.0
                    };
                    bf16::from_f32(x.to_f32() * gain * absent)
                });
                scaled.collect()
            })
        }

        /// Checks every 61st token-major row of `got` against an FP64 softmax over heads of `head`
        /// features, whose scores round to BF16 before they are scaled.
        fn check([query, key, value]: &[Vec<bf16>; 3], got: &[bf16], head: usize) {
            let (mut error, mut norm) = (0.0f64, 0.0f64);
            for row in (0..Rows::SIZE).step_by(61) {
                for first in (0..Width::SIZE).step_by(head) {
                    let at = |rows: &[bf16], row: usize, feature: usize| {
                        f64::from(rows[row * Width::SIZE + first + feature].to_f32())
                    };
                    let scores: Vec<f64> = (0..LIVE)
                        .map(|k| {
                            let dot: f64 =
                                (0..head).map(|d| at(query, row, d) * at(key, k, d)).sum();
                            0.125 * f64::from(bf16::from_f32(dot as f32).to_f32())
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                    let mass: f64 = weights.iter().sum();
                    for feature in 0..head {
                        let sum: f64 = (weights.iter().enumerate())
                            .map(|(k, weight)| weight * at(value, k, feature))
                            .sum();
                        let want = sum / mass;
                        let found = at(got, row, feature);
                        assert!(found.is_finite(), "row {row} feature {}", first + feature);
                        error += (found - want).powi(2);
                        norm += want.powi(2);
                    }
                }
            }
            let relative = (error / norm).sqrt();
            assert!(relative < 1e-2, "relative L2 {relative}");
        }

        /// Head-major and token-major rows, of four and of two heads a cluster, attend the visible keys
        /// alone.
        #[tokio::test(flavor = "current_thread")]
        async fn attends_the_visible_keys() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let visible = (0..Key::SIZE).map(|at| bf16::from_f32(f32::from(at < LIVE)));
            let visible = HostTensor::<bf16, m![Key]>::from_vec(visible.collect::<Vec<_>>());
            let visible = visible.to_hbm(&mut device.pdma).await.unwrap();
            let tokens = tokens();
            let mut rows = Vec::new();
            let mut major = Vec::new();
            for tokens in &tokens {
                let tokens = HostTensor::<bf16, m![Rows, Width]>::from_vec(tokens.clone());
                rows.push(tokens.to_hbm(&mut device.pdma).await.unwrap());
                major.push(tokens.to_hbm(&mut device.pdma).await.unwrap());
            }
            let rows: [_; 3] = rows.try_into().ok().unwrap();
            let major: [_; 3] = major.try_into().ok().unwrap();
            let got = launch(attend_rows, (&mut device, &rows, &visible))
                .await
                .unwrap();
            let got = got
                .to_host::<m![Rows, Width]>(&mut device.pdma)
                .await
                .unwrap();
            check(&tokens, &got.into_vec(), Wide::SIZE);
            let got = launch(attend_major, (&mut device, &major, &visible))
                .await
                .unwrap();
            let got = got
                .to_host::<m![Rows, Width]>(&mut device.pdma)
                .await
                .unwrap();
            check(&tokens, &got.into_vec(), Narrow::SIZE);
        }
    }
}

/// The SiLU of both timesteps' features, rounded to BF16.
fn activate<In: AxisName, C: M>(
    device: &mut Device,
    time: HbmTensorView<'_, f32, C, m![Timestep, In]>,
) -> DmTensor<bf16, C, m![2], m![1 # 256], m![Timestep, In]> {
    let time = contramap::<
        DmTensor<f32, C, m![2], m![1 # 256], m![Timestep, In]>,
        { Transport::Tdma },
        (),
        _,
    >(device, time);
    map(
        device,
        Map::<DmTensor<bf16, _, _, _, _>>::on(|x| x.stash().sigmoid().mul(Stash)),
        time.view(),
    )
}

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

/// The registers of a key span.
fn hold_keys(device: &mut Device, keys: &KeyRows) -> KeyRegister {
    contramap::<KeyRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, keys)
}

/// The registers of a value span.
fn hold_values(device: &mut Device, values: &Values) -> ValueRegister {
    contramap::<ValueRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, values)
}
