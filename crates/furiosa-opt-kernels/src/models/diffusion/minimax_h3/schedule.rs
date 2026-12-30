//! The denoiser's joint blocks as one flat program, with exact online-softmax attention.
//!
//! - The clusters split a tile's rows and share every weight. A register of 64 rows meets each
//!   weight, and the slices of 32 input parts sum their partials.

use super::block::mapping::*;
use super::block::{BlockWeights, Enter, Leave, Request};
use super::denoiser::Denoiser;
use super::embeddings;
use crate::functional::activation::Silu;
use crate::functional::activation::elementwise::zero;
use crate::functional::attention::packed::Timestep;
use crate::functional::linear::register::project_rows;
use crate::functional::shape::name_copies;
use crate::primitives::contramap::{AllGather, Columns};
use crate::primitives::hardware::layout;
use crate::primitives::hardware::layout::{Hbm, SizeOf};
use crate::primitives::hardware::ve::{Packets, Turned};
use crate::primitives::reduce::{Across, Along, Everywhere, SliceReduce};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Contract, Map, Monoid, Reduce, Transport, ZipWith, contract, contramap, map, reduce, zip_with,
};
use crate::tensor::memory;
use crate::{Module, Scheduled};
use furiosa_opt_std::prelude::*;

const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };
const EPSILON: f32 = 1e-5;
/// `1 / sqrt(Head)`.
const SCALE: f32 = core::f32::consts::FRAC_1_SQRT_2 / 8.0;
const _: () = assert!(Head::SIZE == 128);
const NEG_LARGE: f32 = -1.0e30;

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
            let mut local = LocalModulation::new();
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
            // SAFETY: `ModRows` is four copies a timestep, and `FullMod == Modality * ModChunks *
            // Width`.
            let of_runs = unsafe {
                mods.view().reshape::<Chip, m![
                    1,
                    ModRows / GroupRun,
                    GroupTile % GroupRun,
                    Modality,
                    ModChunks,
                    Width
                ]>()
            };
            // SAFETY: as above, a group at a time.
            let of_groups = unsafe {
                mods.view().reshape::<Chip, m![
                    1,
                    ModRows / GroupOne,
                    GroupTile % GroupOne,
                    Modality,
                    ModChunks,
                    Width
                ]>()
            };
            let audio = text_groups.min(MAX_TEXT_GROUPS);
            let video_tile = (audio + AUDIO_GROUPS).div_ceil(GroupTile::SIZE);
            let mut tiles = ModulationTiles::new();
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
            let gain: RowsParam = name_copies(gain);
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
                    let squares = mean_square(device, &rows);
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
            let normed =
                contramap::<Hidden, { Transport::Tdma }, (), _>(device, (Hidden::new(), 0, &first));
            let second = load(device, 1.min(last));
            let second = norm(device, &second);
            let mut normed = contramap::<Hidden, { Transport::Tdma }, (), _>(
                device,
                (normed, 1.min(last), &second),
            );
            // The rows of an early exchange lie in a buffer of their own, which no later store
            // touches.
            let even_window: Window = {
                let alone = RowGroups::<GroupTile>::new();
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
                let alone = RowGroups::<GroupTile>::new();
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
            let weight: QkvPanel = name_copies(qkv);
            let gain =
                contramap::<HeadGainCopies, { Transport::Tdma }, (), _>(device, &weights.qk_norm);
            let gain: HeadGain = name_copies(gain);
            let mut heads: HeadStore = (Heads::new(), Heads::new(), ValueHeads::new());

            // Stores a block's rotated queries and keys.
            let store = |device: &mut Device,
                         turned: &PartHeads,
                         block: usize,
                         (query, key, _): &mut HeadStore| {
                let part = turned.view().slice_tile::<m![QueryKey], 1, HeadsOf>(0);
                // SAFETY: blocks of eight row groups are contiguous.
                let into = unsafe { query.view_mut().reshape::<Chip, HeadBlocks<JoinedGroups>>() }
                    .tile::<m![JoinedGroups / 8], 1, HeadBlock<JoinedGroups>>(block);
                contramap::<_, { Transport::Tdma }, (), _>(device, (part, into));
                let part = turned.view().slice_tile::<m![QueryKey], 1, HeadsOf>(1);
                // SAFETY: as above.
                let into = unsafe { key.view_mut().reshape::<Chip, HeadBlocks<KeyGroups>>() }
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
                // SAFETY: the trailing 40 features of a cluster's 16 parts are its first five value
                // heads.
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
                // SAFETY: the first five slots are `SplitLanes`, and `GroupBlock` is `KeyGroups %
                // 8`.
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
                contramap::<_, { Transport::Tdma }, (), _>(device, (whole, to));

                heads
            };
            // The cosines and sines of a row block, in the slices of every head.
            let angles = |device: &mut Device, block: usize| -> (AngleRegister, AngleRegister) {
                let cos = contramap::<AngleCopies, { Transport::Tdma }, (), _>(
                    device,
                    (&request.cos, block),
                );
                let cos: Angles = name_copies(cos);
                let sin = contramap::<AngleCopies, { Transport::Tdma }, (), _>(
                    device,
                    (&request.sin, block),
                );
                let sin: Angles = name_copies(sin);
                (
                    contramap::<AngleRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, &cos),
                    contramap::<AngleRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, &sin),
                )
            };
            // Normalizes a block's heads and rotates them by their rows' angles: `low * cos - high
            // * sin` of a head's halves, then `low * sin + high * cos`.
            let rotate = |device: &mut Device,
                          raw: &PartHeads,
                          (cos, sin): &(AngleRegister, AngleRegister)|
             -> PartHeads {
                type Turn = ZipWith<HalfHeads, Interleave<m![Row % 8, Head % 64 / 8]>>;
                let squares = reduce(
                    device,
                    Reduce::<
                        { Monoid::Sum },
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
                        |x| x.narrow().square(),
                        |sum| sum.div(const { Head::SIZE as f32 }).pad().plus(EPSILON),
                    ),
                    raw.view(),
                );
                let inverse = map(
                    device,
                    Map::<HeadRoot, (), { Tu::Sub }>::on(|square| square.rsqrt()),
                    squares.view(),
                );
                let gain = contramap::<HeadGainRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &gain,
                );
                let heads = zip_with(
                    device,
                    ZipWith::<PartHeads>::on(|x, (inverse, gain)| x.mul(inverse).mul1(gain)),
                    (raw.view(), (&inverse, &gain)),
                );
                let mut turned = PartHeads::new();
                let half = |half: usize| heads.view().tile::<m![Head / 64], 1, HalfHead>(half);
                let low = turned.view_mut().tile::<m![Head / 64], 1, HalfHeadMut>(0);
                zip_with(
                    device,
                    Turn::on(|pair, (cos, sin)| pair.mul(cos, ()).mul1((), sin).zip_sub()),
                    (half(0), half(1), (cos, sin), low),
                );
                let high = turned.view_mut().tile::<m![Head / 64], 1, HalfHeadMut>(1);
                zip_with(
                    device,
                    Turn::on(|pair, (sin, cos)| pair.mul(sin, ()).mul1((), cos).zip_add()),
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
                let mut projected = Lanes::new();
                project_rows::<168, _, _, _, _, _, _, _, _, _, _>(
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
                    angles: angles(device, block),
                }
            };
            // Loads block `block` of `rows` for the step after the next, and rotates the heads.
            let finish = |device: &mut Device,
                          step: Step,
                          (rows, block): (&WindowRows, usize)|
             -> (QkvRegister, QkvRows, (Lanes, PartHeads)) {
                let act = name_copies(contramap::<QkvRowsCopies, { Transport::Tdma }, (), _>(
                    device,
                    (rows, block),
                ));
                let turned = rotate(device, &step.heads, &step.angles);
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
                name_copies(contramap::<QkvRowsCopies, { Transport::Tdma }, (), _>(
                    device,
                    (&even, 0),
                )),
                name_copies(contramap::<QkvRowsCopies, { Transport::Tdma }, (), _>(
                    device,
                    (&even, 1),
                )),
                zero(device),
                zero(device),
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
            let turns = angles(device, last);
            let turned = rotate(device, &turned, &turns);
            store(device, &turned, last, &mut heads);

            // Padding keys up to an odd number of spans repeat row tile 0 with zero values, so no
            // row maximum moves.
            let (query, mut key, mut value) = heads;
            let tiles = ChipAxis::SIZE * row_tiles;
            // SAFETY: row tiles are contiguous.
            let first = unsafe {
                key.view()
                    .reshape::<Chip, m![HeadPad, KeyGroups / GroupTile, GroupTile, Row, Head]>()
            }
            .tile::<m![KeyGroups / GroupTile], 1, m![
                HeadPad,
                KeyGroups / GroupTile = 1 # (KeyGroups / GroupTile),
                GroupTile,
                Row,
                Head
            ]>(0);
            let pad_key = contramap::<Strip, { Transport::Tdma }, (), _>(device, first);
            let pad_value: ValueTile = zero(device);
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

        // # Exact online softmax over an odd number of key spans
        let attended = device.scope("attend", |device| {
            // A tile attends one key span of its heads at a time, in `Copies` of it, under a rising
            // row maximum.
            let spans = key_spans(live_joined_rows);
            let tails = live_joined_rows.div_ceil(QueryTail::SIZE);
            let mut attended = JoinedHeads::new();
            // The row maximum of no rows.
            let mut floor = Peaks::new();
            floor.view_mut().memset(NEG_LARGE, &mut device.sub);

            // # Whole query tiles, one head slot each
            {
                type Slots = HeadOne;
                type Copies = m![8];
                // Tiles that hold the same query rows of different slots, one after the other.
                let groups = const { ClusterHeads::SIZE.div_ceil(Slots::SIZE) };
                let count = tails / 4 * groups;
                // Query rows before the first tile's, in tiles.
                let first = 0;
                // Slot group and row tile of a query tile.
                let place = |tile: usize| (tile % groups, first + tile / groups);
                let queries = |device: &mut Device, tile: usize| -> QueryRows {
                    let rows = at::<
                        m![{ HeadCluster }],
                        m![HeadPad % 8 / ({ Symbol<Slots> })],
                        m![HeadPad % ({ Symbol<Slots> })],
                        m![JoinedGroups / ({ Symbol<TileGroups<Slots>> })],
                        m![JoinedGroups % ({ Symbol<TileGroups<Slots>> }), Row, Head],
                        _,
                        _,
                        _,
                    >(query.view(), place(tile));
                    let tile =
                        contramap::<TileHeads<Slots>, { Transport::Tdma }, (), _>(device, rows);
                    // SAFETY: `QueryGroup * QueryShare * QueryRow` rows follow in order.
                    unsafe { tile.reshape() }
                };
                // Key span `k` of the heads of `tile`, a copy for each query slice group.
                let keys = |device: &mut Device, (tile, k): (usize, usize)| -> KeyRows {
                    let span =
                        at::<
                            m![{ HeadCluster }],
                            m![HeadPad % 8 / ({ Symbol<Slots> })],
                            m![HeadPad % ({ Symbol<Slots> })],
                            m![KeyGroups / 160],
                            m![KeyGroups % 160, Row, Head],
                            _,
                            _,
                            _,
                        >(key.view(), (place(tile).0, k % KeySpans::SIZE));
                    let span = contramap::<SpanHeads<Slots, Copies>, { Transport::Tdma }, (), _>(
                        device, span,
                    );
                    // SAFETY: slots by copies are `QueryGroup`, and a span is `KeyShare * KeyBlock`
                    // rows.
                    unsafe { span.reshape() }
                };
                // Value span `k` of the heads of `tile`, and its channels' place above eight copies
                // of its visibility.
                let values = |device: &mut Device,
                              (tile, k): (usize, usize)|
                 -> (ValueSquares, Values) {
                    let span =
                        at::<
                            m![ValueHalf],
                            m![KeyGroups / 160],
                            m![KeyGroups % 160, Row / 8],
                            m![ValueLanes / 128 / ({ Symbol<Slots> })],
                            ValueSquare<Slots>,
                            _,
                            _,
                            _,
                        >(value.view(), (k % KeySpans::SIZE, place(tile).0));
                    let span = contramap::<SpanValues<Slots, Copies>, { Transport::Tdma }, (), _>(
                        device, span,
                    );
                    // SAFETY: slots by copies are `QueryGroup`, and a span is `KeyShare * KeyBlock`
                    // rows.
                    let span: ValueSquares = unsafe { span.reshape() };
                    let mut staged = Values::new();
                    let ones = staged
                        .view_mut()
                        .tile::<m![Channel], 8, OnesPlace>(Head::SIZE);
                    // SAFETY: trailing 8 channels hold one visibility copy per query slice group.
                    let ones =
                        unsafe { ones.reshape::<Chip, EachCluster, m![8, KeyShare], OnesValues>() };
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            request
                                .visible
                                .view()
                                .tile::<m![KeySpans], 1, VisibleSpan>(k),
                            ones,
                        ),
                    );
                    (span, staged)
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
                    // A load waits for all that `Main` was given before it: here the row maximum,
                    // not a score.
                    let next_key = keys(device, next_key);
                    let next = values(device, next_values);
                    // `Main` has time under the exponential, and the engine is free until that
                    // starts.
                    let factor = zip_with(
                        device,
                        ZipWith::<Peaks>::on(|peak, previous: &PeakRegister| {
                            peak.sub(previous).neg_exp()
                        }),
                        (scored.peak.view(), &scored.previous),
                    );
                    let scores = contract(
                        device,
                        Contract::<Scores, { Transport::Switch(Tu::Main) }>::new(),
                        (queries, &scored.key),
                    );
                    let weights = {
                        let spread = contramap::<PeakCopies, { Transport::Switch(Tu::Sub) }, (), _>(
                            device,
                            &scored.peak,
                        );
                        // SAFETY: every key slice of a query group holds the same copy.
                        let spread: PeakSpread = unsafe { spread.reshape() };
                        zip_with(
                            device,
                            ZipWith::<Weights, (), { Tu::Sub }>::on(
                                |score, peak: &Vrf<_, _, _>| {
                                    score.fma_neg_scale(peak, SCALE).neg_exp()
                                },
                            ),
                            (scored.scores.view(), &spread),
                        )
                    };
                    let product = contract(
                        device,
                        Contract::<Sums, { Transport::Direct(Tu::Main) }>::new(),
                        (&weights, &scored.values),
                    );
                    let previous = contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, peak,
                    );
                    let factor = contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &factor,
                    );
                    let key = contramap::<KeyRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &next_key,
                    );
                    let values = {
                        let (span, mut staged) = next;
                        let head = staged.view_mut().tile::<m![Channel], 128, HeadPlace>(0);
                        // SAFETY: leading 128 channels of `Channel = 136` hold the value head.
                        let head =
                            unsafe { head.reshape::<Chip, HeadCluster, KeySlices, HeadValues>() };
                        contramap::<
                            PaddedValues,
                            { Transport::Te(Tu::Sub) },
                            Columns<bf16, m![1], m![Head], m![KeyBlock]>,
                            _,
                        >(device, (span.view(), head));
                        staged
                    };
                    let sums = zip_with(
                        device,
                        ZipWith::<Sums, SumRuns>::on(|pair, factor: &PeakRegister| {
                            pair.mul(factor, ()).zip_add()
                        }),
                        (scored.sums.view(), product.view(), &factor),
                    );
                    let peak = reduce(
                        device,
                        Reduce::<{ Monoid::Max }, Peaks, Across<m![QueryShare], KeyBlock>>::on(
                            |score| score.mul(SCALE),
                            |peak| peak.pad().max(&previous),
                        ),
                        scores.view(),
                    );
                    // The contraction no longer reads its bank.
                    let values = contramap::<ValueRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &values,
                    );
                    Scored {
                        scores,
                        values,
                        previous,
                        peak,
                        sums,
                        key,
                    }
                };
                // Stores the means of `tile`, whose sums the step after its last span clears.
                let store = |device: &mut Device,
                             tile: usize,
                             ended: &Scored,
                             mut into: JoinedHeads|
                 -> JoinedHeads {
                    let means = {
                        let ones = ended
                            .sums
                            .view()
                            .tile::<m![Channel], 8, m![QueryRow, Channel = 8 # Channel]>(
                                Head::SIZE,
                            );
                        // SAFETY: trailing 8 channels hold the replicated per-row softmax mass.
                        let mass =
                            unsafe { ones.reshape::<Chip, HeadCluster, QuerySlices, MassPlace>() };
                        let mass = contramap::<MassRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, mass,
                        );
                        let values = ended
                            .sums
                            .view()
                            .tile::<m![Channel], 128, m![QueryRow, Channel = 128 # Channel]>(0);
                        // SAFETY: leading 128 channels hold the weighted value sums.
                        let values = unsafe {
                            values.reshape::<Chip, HeadCluster, QuerySlices, MeanPlace>()
                        };
                        zip_with(
                            device,
                            ZipWith::<Means, (), { Tu::Sub }>::on(|sum, mass: &Vrf<_, _, _>| {
                                sum.div(mass)
                            }),
                            (values, &mass),
                        )
                    };
                    // SAFETY: `QueryRow == Row`, and a tile's slots and row groups lie over the
                    // slices in order.
                    let means: Dm<HeadCluster, TileSlice<Slots>, m![Row, Head]> =
                        unsafe { means.reshape() };
                    // Turned to 32 features by row, a slice's store is one run.
                    let means = contramap::<
                        Dm<_, _, m![Head / 32, Row, Head % 32]>,
                        { Transport::Direct(Tu::Sub) },
                        (),
                        _,
                    >(device, means.view());
                    // Slot `h` of cluster `c` leaves as attended head `2 * h + c`.
                    let (group, rows) = place(tile);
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
                    into
                };

                // A tile's last span is weighed beside the scores of the next tile's first, so
                // `Main` does not wait between two tiles. Every step reads one score buffer and
                // writes the other, so a loop trip takes two steps: it returns its state to the
                // buffers it came in, which it cannot reuse in between.
                let once = count.min(1);
                // The last tile starts itself again, and nothing reads those scores.
                let next = |tile: usize| (tile + 1).min(count - 1);
                let mut tile_queries = queries(device, 0);
                // The first span of tile 0.
                let mut scored = {
                    let key = keys(device, (0, 0));
                    let key = contramap::<KeyRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &key,
                    );
                    let scores = contract(
                        device,
                        Contract::<Scores, { Transport::Switch(Tu::Main) }>::new(),
                        (&tile_queries, &key),
                    );
                    let next_key = keys(device, (0, 1));
                    let next = values(device, (0, 0));
                    let previous = contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &floor,
                    );
                    let sums: Sums = zero(device);
                    let peak = reduce(
                        device,
                        Reduce::<{ Monoid::Max }, Peaks, Across<m![QueryShare], KeyBlock>>::on(
                            |score| score.mul(SCALE),
                            |peak| peak.pad().max(&previous),
                        ),
                        scores.view(),
                    );
                    let key = contramap::<KeyRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &next_key,
                    );
                    let values = {
                        let (span, mut staged) = next;
                        let head = staged.view_mut().tile::<m![Channel], 128, HeadPlace>(0);
                        // SAFETY: leading 128 channels of `Channel = 136` hold the value head.
                        let head =
                            unsafe { head.reshape::<Chip, HeadCluster, KeySlices, HeadValues>() };
                        contramap::<
                            PaddedValues,
                            { Transport::Te(Tu::Sub) },
                            Columns<bf16, m![1], m![Head], m![KeyBlock]>,
                            _,
                        >(device, (span.view(), head));
                        staged
                    };
                    let values = contramap::<ValueRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &values,
                    );
                    Scored {
                        scores,
                        values,
                        previous,
                        peak,
                        sums,
                        key,
                    }
                };
                for pair in 0..count / 2 {
                    let (even, odd) = (2 * pair, 2 * pair + 1);
                    let odd_queries = queries(device, odd);
                    for k in 0..spans / 2 - 1 {
                        let k = 2 * k;
                        let key = (even, (k + 3).min(spans - 1));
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
                        let (key, values) = ((even, spans - 1), (even, spans - 2));
                        let before =
                            span(device, key, values, &tile_queries, &scored, &scored.peak);
                        scored = span(
                            device,
                            (odd, 0),
                            (even, spans - 1),
                            &tile_queries,
                            &before,
                            &before.peak,
                        );
                    }
                    for _ in 0..once {
                        let ended = span(device, (odd, 1), (odd, 0), &odd_queries, &scored, &floor);
                        attended = store(device, even, &ended, attended);
                        scored = span(
                            device,
                            (odd, 2),
                            (odd, 1),
                            &odd_queries,
                            &ended,
                            &ended.peak,
                        );
                    }
                    tile_queries = queries(device, next(odd));
                    for k in 1..spans / 2 {
                        let k = 2 * k - 1;
                        let key = (odd, (k + 3).min(spans - 1));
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
                        let (key, values) = ((next(odd), 0), (odd, spans - 1));
                        let before = span(device, key, values, &odd_queries, &scored, &scored.peak);
                        let (key, values) = ((next(odd), 1), (next(odd), 0));
                        scored = span(device, key, values, &tile_queries, &before, &floor);
                        attended = store(device, odd, &scored, attended);
                    }
                }
                if count % 2 == 1 {
                    // Nothing follows this tile, so its last pair may load the last keys for no
                    // one.
                    let tile = count - 1;
                    for k in 0..spans / 2 {
                        let k = 2 * k;
                        let key = (tile, (k + 3).min(spans - 1));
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
                    attended = store(device, tile, &ended, attended);
                }
            }

            // # The query tails, four head slots a tile
            {
                type Slots = HeadQuad;
                type Copies = m![2];
                // Tiles that hold the same query rows of different slots, one after the other.
                let groups = const { ClusterHeads::SIZE.div_ceil(Slots::SIZE) };
                let count = tails % 4 * groups;
                // Query rows before the first tile's, in tiles. Full capacity leaves no tail, and a
                // chain of no tiles still reads its first.
                let first = (tails / 4 * 4).min(const { JoinedCap::SIZE / QueryTail::SIZE - 1 });
                // Slot group and row tile of a query tile.
                let place = |tile: usize| (tile % groups, first + tile / groups);
                let queries = |device: &mut Device, tile: usize| -> QueryRows {
                    let rows = at::<
                        m![{ HeadCluster }],
                        m![HeadPad % 8 / ({ Symbol<Slots> })],
                        m![HeadPad % ({ Symbol<Slots> })],
                        m![JoinedGroups / ({ Symbol<TileGroups<Slots>> })],
                        m![JoinedGroups % ({ Symbol<TileGroups<Slots>> }), Row, Head],
                        _,
                        _,
                        _,
                    >(query.view(), place(tile));
                    let tile =
                        contramap::<TileHeads<Slots>, { Transport::Tdma }, (), _>(device, rows);
                    // SAFETY: `QueryGroup * QueryShare * QueryRow` rows follow in order.
                    unsafe { tile.reshape() }
                };
                // Key span `k` of the heads of `tile`, a copy for each query slice group.
                let keys = |device: &mut Device, (tile, k): (usize, usize)| -> KeyRows {
                    let span =
                        at::<
                            m![{ HeadCluster }],
                            m![HeadPad % 8 / ({ Symbol<Slots> })],
                            m![HeadPad % ({ Symbol<Slots> })],
                            m![KeyGroups / 160],
                            m![KeyGroups % 160, Row, Head],
                            _,
                            _,
                            _,
                        >(key.view(), (place(tile).0, k % KeySpans::SIZE));
                    let span = contramap::<SpanHeads<Slots, Copies>, { Transport::Tdma }, (), _>(
                        device, span,
                    );
                    // SAFETY: slots by copies are `QueryGroup`, and a span is `KeyShare * KeyBlock`
                    // rows.
                    unsafe { span.reshape() }
                };
                // Value span `k` of the heads of `tile`, and its channels' place above eight copies
                // of its visibility.
                let values = |device: &mut Device,
                              (tile, k): (usize, usize)|
                 -> (ValueSquares, Values) {
                    let span =
                        at::<
                            m![ValueHalf],
                            m![KeyGroups / 160],
                            m![KeyGroups % 160, Row / 8],
                            m![ValueLanes / 128 / ({ Symbol<Slots> })],
                            ValueSquare<Slots>,
                            _,
                            _,
                            _,
                        >(value.view(), (k % KeySpans::SIZE, place(tile).0));
                    let span = contramap::<SpanValues<Slots, Copies>, { Transport::Tdma }, (), _>(
                        device, span,
                    );
                    // SAFETY: slots by copies are `QueryGroup`, and a span is `KeyShare * KeyBlock`
                    // rows.
                    let span: ValueSquares = unsafe { span.reshape() };
                    let mut staged = Values::new();
                    let ones = staged
                        .view_mut()
                        .tile::<m![Channel], 8, OnesPlace>(Head::SIZE);
                    // SAFETY: trailing 8 channels hold one visibility copy per query slice group.
                    let ones =
                        unsafe { ones.reshape::<Chip, EachCluster, m![8, KeyShare], OnesValues>() };
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            request
                                .visible
                                .view()
                                .tile::<m![KeySpans], 1, VisibleSpan>(k),
                            ones,
                        ),
                    );
                    (span, staged)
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
                    // A load waits for all that `Main` was given before it: here the row maximum,
                    // not a score.
                    let next_key = keys(device, next_key);
                    let next = values(device, next_values);
                    // `Main` has time under the exponential, and the engine is free until that
                    // starts.
                    let factor = zip_with(
                        device,
                        ZipWith::<Peaks>::on(|peak, previous: &PeakRegister| {
                            peak.sub(previous).neg_exp()
                        }),
                        (scored.peak.view(), &scored.previous),
                    );
                    let scores = contract(
                        device,
                        Contract::<Scores, { Transport::Switch(Tu::Main) }>::new(),
                        (queries, &scored.key),
                    );
                    let weights = {
                        let spread = contramap::<PeakCopies, { Transport::Switch(Tu::Sub) }, (), _>(
                            device,
                            &scored.peak,
                        );
                        // SAFETY: every key slice of a query group holds the same copy.
                        let spread: PeakSpread = unsafe { spread.reshape() };
                        zip_with(
                            device,
                            ZipWith::<Weights, (), { Tu::Sub }>::on(
                                |score, peak: &Vrf<_, _, _>| {
                                    score.fma_neg_scale(peak, SCALE).neg_exp()
                                },
                            ),
                            (scored.scores.view(), &spread),
                        )
                    };
                    let product = contract(
                        device,
                        Contract::<Sums, { Transport::Direct(Tu::Main) }>::new(),
                        (&weights, &scored.values),
                    );
                    let previous = contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, peak,
                    );
                    let factor = contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &factor,
                    );
                    let key = contramap::<KeyRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &next_key,
                    );
                    let values = {
                        let (span, mut staged) = next;
                        let head = staged.view_mut().tile::<m![Channel], 128, HeadPlace>(0);
                        // SAFETY: leading 128 channels of `Channel = 136` hold the value head.
                        let head =
                            unsafe { head.reshape::<Chip, HeadCluster, KeySlices, HeadValues>() };
                        contramap::<
                            PaddedValues,
                            { Transport::Te(Tu::Sub) },
                            Columns<bf16, m![1], m![Head], m![KeyBlock]>,
                            _,
                        >(device, (span.view(), head));
                        staged
                    };
                    let sums = zip_with(
                        device,
                        ZipWith::<Sums, SumRuns>::on(|pair, factor: &PeakRegister| {
                            pair.mul(factor, ()).zip_add()
                        }),
                        (scored.sums.view(), product.view(), &factor),
                    );
                    let peak = reduce(
                        device,
                        Reduce::<{ Monoid::Max }, Peaks, Across<m![QueryShare], KeyBlock>>::on(
                            |score| score.mul(SCALE),
                            |peak| peak.pad().max(&previous),
                        ),
                        scores.view(),
                    );
                    // The contraction no longer reads its bank.
                    let values = contramap::<ValueRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &values,
                    );
                    Scored {
                        scores,
                        values,
                        previous,
                        peak,
                        sums,
                        key,
                    }
                };
                // Stores the means of `tile`, whose sums the step after its last span clears.
                let store = |device: &mut Device,
                             tile: usize,
                             ended: &Scored,
                             mut into: JoinedHeads|
                 -> JoinedHeads {
                    let means = {
                        let ones = ended
                            .sums
                            .view()
                            .tile::<m![Channel], 8, m![QueryRow, Channel = 8 # Channel]>(
                                Head::SIZE,
                            );
                        // SAFETY: trailing 8 channels hold the replicated per-row softmax mass.
                        let mass =
                            unsafe { ones.reshape::<Chip, HeadCluster, QuerySlices, MassPlace>() };
                        let mass = contramap::<MassRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, mass,
                        );
                        let values = ended
                            .sums
                            .view()
                            .tile::<m![Channel], 128, m![QueryRow, Channel = 128 # Channel]>(0);
                        // SAFETY: leading 128 channels hold the weighted value sums.
                        let values = unsafe {
                            values.reshape::<Chip, HeadCluster, QuerySlices, MeanPlace>()
                        };
                        zip_with(
                            device,
                            ZipWith::<Means, (), { Tu::Sub }>::on(|sum, mass: &Vrf<_, _, _>| {
                                sum.div(mass)
                            }),
                            (values, &mass),
                        )
                    };
                    // SAFETY: `QueryRow == Row`, and a tile's slots and row groups lie over the
                    // slices in order.
                    let means: Dm<HeadCluster, TileSlice<Slots>, m![Row, Head]> =
                        unsafe { means.reshape() };
                    // Turned to 32 features by row, a slice's store is one run.
                    let means = contramap::<
                        Dm<_, _, m![Head / 32, Row, Head % 32]>,
                        { Transport::Direct(Tu::Sub) },
                        (),
                        _,
                    >(device, means.view());
                    // Slot `h` of cluster `c` leaves as attended head `2 * h + c`.
                    let (group, rows) = place(tile);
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
                    into
                };

                // A tile's last span is weighed beside the scores of the next tile's first, so
                // `Main` does not wait between two tiles. Every step reads one score buffer and
                // writes the other, so a loop trip takes two steps: it returns its state to the
                // buffers it came in, which it cannot reuse in between.
                let once = count.min(1);
                // The last tile starts itself again, and nothing reads those scores.
                let next = |tile: usize| (tile + 1).min(count - 1);
                let mut tile_queries = queries(device, 0);
                // The first span of tile 0.
                let mut scored = {
                    let key = keys(device, (0, 0));
                    let key = contramap::<KeyRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &key,
                    );
                    let scores = contract(
                        device,
                        Contract::<Scores, { Transport::Switch(Tu::Main) }>::new(),
                        (&tile_queries, &key),
                    );
                    let next_key = keys(device, (0, 1));
                    let next = values(device, (0, 0));
                    let previous = contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &floor,
                    );
                    let sums: Sums = zero(device);
                    let peak = reduce(
                        device,
                        Reduce::<{ Monoid::Max }, Peaks, Across<m![QueryShare], KeyBlock>>::on(
                            |score| score.mul(SCALE),
                            |peak| peak.pad().max(&previous),
                        ),
                        scores.view(),
                    );
                    let key = contramap::<KeyRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &next_key,
                    );
                    let values = {
                        let (span, mut staged) = next;
                        let head = staged.view_mut().tile::<m![Channel], 128, HeadPlace>(0);
                        // SAFETY: leading 128 channels of `Channel = 136` hold the value head.
                        let head =
                            unsafe { head.reshape::<Chip, HeadCluster, KeySlices, HeadValues>() };
                        contramap::<
                            PaddedValues,
                            { Transport::Te(Tu::Sub) },
                            Columns<bf16, m![1], m![Head], m![KeyBlock]>,
                            _,
                        >(device, (span.view(), head));
                        staged
                    };
                    let values = contramap::<ValueRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &values,
                    );
                    Scored {
                        scores,
                        values,
                        previous,
                        peak,
                        sums,
                        key,
                    }
                };
                for pair in 0..count / 2 {
                    let (even, odd) = (2 * pair, 2 * pair + 1);
                    let odd_queries = queries(device, odd);
                    for k in 0..spans / 2 - 1 {
                        let k = 2 * k;
                        let key = (even, (k + 3).min(spans - 1));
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
                        let (key, values) = ((even, spans - 1), (even, spans - 2));
                        let before =
                            span(device, key, values, &tile_queries, &scored, &scored.peak);
                        scored = span(
                            device,
                            (odd, 0),
                            (even, spans - 1),
                            &tile_queries,
                            &before,
                            &before.peak,
                        );
                    }
                    for _ in 0..once {
                        let ended = span(device, (odd, 1), (odd, 0), &odd_queries, &scored, &floor);
                        attended = store(device, even, &ended, attended);
                        scored = span(
                            device,
                            (odd, 2),
                            (odd, 1),
                            &odd_queries,
                            &ended,
                            &ended.peak,
                        );
                    }
                    tile_queries = queries(device, next(odd));
                    for k in 1..spans / 2 {
                        let k = 2 * k - 1;
                        let key = (odd, (k + 3).min(spans - 1));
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
                        let (key, values) = ((next(odd), 0), (odd, spans - 1));
                        let before = span(device, key, values, &odd_queries, &scored, &scored.peak);
                        let (key, values) = ((next(odd), 1), (next(odd), 0));
                        scored = span(device, key, values, &tile_queries, &before, &floor);
                        attended = store(device, odd, &scored, attended);
                    }
                }
                if count % 2 == 1 {
                    // Nothing follows this tile, so its last pair may load the last keys for no
                    // one.
                    let tile = count - 1;
                    for k in 0..spans / 2 {
                        let k = 2 * k;
                        let key = (tile, (k + 3).min(spans - 1));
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
                    attended = store(device, tile, &ended, attended);
                }
            }

            attended
        });

        // # Output projection of the attended rows, back on the chip that owns them
        let (residual, normed) = device.scope("project_attended", |device| {
            let gain = contramap::<ParamCopies, { Transport::Tdma }, (), _>(device, &weights.norm2);
            let gain: RowsParam = name_copies(gain);
            let weight =
                contramap::<OutPanelCopies, { Transport::Tdma }, (), _>(device, &weights.out_proj);
            let weight: OutPanel = name_copies(weight);

            let (mut residual, mut normed) = (Hidden::new(), Hidden::new());
            let last = row_tiles - 1;
            // Copies compact row tile `tile` of every chip to the rows its owner holds.
            let own = |device: &mut Device, tile: usize| -> OwnedTile {
                let mut owned = OwnedTile::new();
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
                    // SAFETY: `LocalAttended` is the seven heads by two clusters, and row groups
                    // keep their order.
                    let into = unsafe {
                        owned.view_mut().reshape::<Chip, m![
                            Source,
                            JoinedGroups % 16,
                            HeadSlot = 7,
                            { HeadCluster },
                            Head / 32,
                            Row,
                            Head % 32
                        ]>()
                    }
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
                // SAFETY: `Source` and `ChipAxis` name the same four chips, and groups are
                // contiguous.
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
                    ZipWith::<Rows, GateRuns>::on(|pair, gate: &ParamRegister| {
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
                name_copies(contramap::<OutRowsCopies, { Transport::Tdma }, (), _>(
                    device, &first,
                ));
            let mut register = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                act.view().tile::<m![Row / 8], 1, OutHalf>(0),
            );
            for pair in 0..row_tiles / 2 {
                let (even, odd) = (2 * pair, 2 * pair + 1);
                let mut out = Parts::new();
                project_rows::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    &register,
                    &weight,
                    out.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0),
                );
                let even_window = exchange(device, &even_owned);
                let odd_owned = own(device, odd + 2);
                let odd_act: OutRows =
                    name_copies(contramap::<OutRowsCopies, { Transport::Tdma }, (), _>(
                        device,
                        &odd_window,
                    ));
                let second = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    act.view().tile::<m![Row / 8], 1, OutHalf>(1),
                );
                project_rows::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    &second,
                    &weight,
                    out.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1),
                );
                let third = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    odd_act.view().tile::<m![Row / 8], 1, OutHalf>(0),
                );

                let mut odd_out = Parts::new();
                project_rows::<168, _, _, _, _, _, _, _, _, _, _>(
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
                act = name_copies(contramap::<OutRowsCopies, { Transport::Tdma }, (), _>(
                    device,
                    &even_window,
                ));
                let fourth = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    odd_act.view().tile::<m![Row / 8], 1, OutHalf>(1),
                );
                (residual, normed) = close(device, staged, even, (residual, normed));
                project_rows::<168, _, _, _, _, _, _, _, _, _, _>(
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
            for _ in 0..row_tiles % 2 {
                let mut out = Parts::new();
                project_rows::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    &register,
                    &weight,
                    out.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0),
                );
                let second = contramap::<OutRegister, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    act.view().tile::<m![Row / 8], 1, OutHalf>(1),
                );
                project_rows::<168, _, _, _, _, _, _, _, _, _, _>(
                    device,
                    &second,
                    &weight,
                    out.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1),
                );
                let staged = stage(device, &out, row_tiles - 1);
                (residual, normed) = close(device, staged, row_tiles - 1, (residual, normed));
            }
            (residual, normed)
        });

        // # Gated feed-forward: `down(silu(gate(x)) * up(x))`
        device.scope("feed_forward", |device| {
            // `silu(gate) * up`, half of the rows at a time: registers hold no more of `up`.
            let swiglu = |device: &mut Device, gate: &InterRows, up: &InterRows| -> InterRows {
                let mut gated = InterRows::new();
                #[unroll]
                for half in 0..2 {
                    let up = up.view().tile::<m![Row / 8], 1, InterHalfRow>(half);
                    let up = contramap::<InterRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, up);
                    let into = gated.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(half);
                    zip_with(device, ZipWith::<InterHalfRows>::on(|gate, up| gate.silu().mul1(up)), (
                            gate.view().tile::<m![Row / 8], 1, InterHalfRow>(half),
                            &up,
                            into,
                        ));
                }
                gated
            };
            let mut residual = residual;
            // Half of the intermediate features at a time.
            #[unroll]
            for half in 0..2 {
                // # `silu(gate(x)) * up(x)` of every row band. A register fills under the
                // projections of the one
                // before it, and the next tile starts before `Sub` gates this one.
                let inter = {
                    let bands = row_tiles * const { GroupTile::SIZE / Band::SIZE };
                    let mut inter = Intermediate::new();
                    // The first gates need the first rows and one weight, so the other weight loads
                    // under them.
                    let mut act: UpRows = name_copies(
                        contramap::<UpRowsCopies, { Transport::Tdma }, (), _>(device, (&normed, 0)),
                    );
                    let mut first = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, UpHalf>(0));
                    let gate_w = &contramap::<UpPanel, { Transport::Tdma }, (), _>(device, &weights.gate_proj[half]);
                    let up_w = &contramap::<UpPanel, { Transport::Tdma }, (), _>(device, &weights.up_proj[half]);
                    for pair in 0..bands / 2 {
                        let (even, odd) = (2 * pair, 2 * pair + 1);
                        let (mut gate, mut up) = (InterRows::new(), InterRows::new());
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &first, gate_w, gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        let odd_act: UpRows = name_copies(
                            contramap::<UpRowsCopies, { Transport::Tdma }, (), _>(device, (&normed, odd)),
                        );
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &first, up_w, up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        let second = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, UpHalf>(1));
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &second, gate_w, gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));
                        let third = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, odd_act.view().tile::<m![Row / 8], 1, UpHalf>(0));
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &second, up_w, up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));

                        let (mut odd_gate, mut odd_up) = (InterRows::new(), InterRows::new());
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &third, gate_w, odd_gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        act = name_copies(
                            contramap::<UpRowsCopies, { Transport::Tdma }, (), _>(device, (&normed, odd + 1)),
                        );
                        let gated = swiglu(device, &gate, &up);
                        inter = contramap::<Intermediate, { Transport::Tdma }, (), _>(device, (inter, even, &gated));
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &third, up_w, odd_up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        let fourth = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, odd_act.view().tile::<m![Row / 8], 1, UpHalf>(1));
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &fourth, gate_w, odd_gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));
                        first = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, UpHalf>(0));
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &fourth, up_w, odd_up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));
                        let gated = swiglu(device, &odd_gate, &odd_up);
                        inter = contramap::<Intermediate, { Transport::Tdma }, (), _>(device, (inter, odd, &gated));
                    }
                    for _ in 0..bands % 2 {
                        let (mut gate, mut up) = (InterRows::new(), InterRows::new());
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &first, gate_w, gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &first, up_w, up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(0));
                        let second = contramap::<UpRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, UpHalf>(1));
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &second, gate_w, gate.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));
                        project_rows::<112, _, _, _, _, _, _, _, _, _, _>(device, &second, up_w, up.view_mut().tile::<m![Row / 8], 1, InterHalfMut>(1));
                        let gated = swiglu(device, &gate, &up);
                        inter = contramap::<Intermediate, { Transport::Tdma }, (), _>(device, (inter, bands - 1, &gated));
                    }
                    inter
                };

                // # `residual + gate * down(inter)` of every row tile, staged as the bands are.
                let weight = contramap::<DownPanelCopies, { Transport::Tdma }, (), _>(device, &weights.down_proj[half]);
                let weight: DownPanel = name_copies(weight);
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
                    let sum = zip_with(device, ZipWith::<Parts, GateRuns>::on(|pair, gate: &PartsParamRegister| {
                        pair.mul(gate, ()).zip_add()
                    }), (down.view(), base.view(), &gate));
                    contramap::<Hidden, { Transport::Tdma }, (), _>(device, (residual, tile, &sum))
                };
                let mut act: DownRows = name_copies(
                    contramap::<DownRowsCopies, { Transport::Tdma }, (), _>(device, (&inter, 0)),
                );
                let mut first = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, DownHalf>(0));
                for pair in 0..row_tiles / 2 {
                    let (even, odd) = (2 * pair, 2 * pair + 1);
                    let mut down = Parts::new();
                    project_rows::<168, _, _, _, _, _, _, _, _, _, _>(device, &first, &weight, down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0));
                    let odd_act: DownRows = name_copies(
                        contramap::<DownRowsCopies, { Transport::Tdma }, (), _>(device, (&inter, odd)),
                    );
                    let second = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, DownHalf>(1));
                    project_rows::<168, _, _, _, _, _, _, _, _, _, _>(device, &second, &weight, down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1));
                    let base = load(device, &residual, even);
                    let third = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, odd_act.view().tile::<m![Row / 8], 1, DownHalf>(0));

                    let mut odd_down = Parts::new();
                    project_rows::<168, _, _, _, _, _, _, _, _, _, _>(device, &third, &weight, odd_down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0));
                    act = name_copies(
                        contramap::<DownRowsCopies, { Transport::Tdma }, (), _>(device, (&inter, odd + 1)),
                    );
                    let fourth = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, odd_act.view().tile::<m![Row / 8], 1, DownHalf>(1));
                    residual = close(device, &down, &base, residual, even);
                    project_rows::<168, _, _, _, _, _, _, _, _, _, _>(device, &fourth, &weight, odd_down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1));
                    let base = load(device, &residual, odd);
                    first = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, DownHalf>(0));
                    residual = close(device, &odd_down, &base, residual, odd);
                }
                for _ in 0..row_tiles % 2 {
                    let tile = row_tiles - 1;
                    let mut down = Parts::new();
                    project_rows::<168, _, _, _, _, _, _, _, _, _, _>(device, &first, &weight, down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(0));
                    let second = contramap::<DownRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, act.view().tile::<m![Row / 8], 1, DownHalf>(1));
                    project_rows::<168, _, _, _, _, _, _, _, _, _, _>(device, &second, &weight, down.view_mut().tile::<m![Row / 8], 1, PartsHalf>(1));
                    let base = load(device, &residual, tile);
                    residual = close(device, &down, &base, residual, tile);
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

        let time = Hbm::<Chip, m![Timestep, { Symbol<embeddings::Time> }]>::view_as(time.view());
        let active = Silu.forward(device, time);
        let mut table = TimeTable::new();
        contramap::<_, { Transport::Tdma }, (), _>(device, (request.time.view(), table.view_mut()));
        #[unroll]
        for row in 0..ModRows::SIZE {
            let from = layout::Dm::<
                Chip,
                m![2],
                m![1 # 256],
                m![TimeStep, Time / 96 = 28, Time % 96],
            >::view_as(active.view())
            .tile::<m![TimeStep], 1, m![TimeStep = 1 # 2, Time / 96 = 28, Time % 96]>(row / 4);
            let to = table
                .view_mut()
                .tile::<m![ModRows], 1, m![ModRows = 1 #{!} 8, Time]>(row)
                .tile::<m![Time / 96], 28, TimeRowMut>(0);
            contramap::<_, { Transport::Tdma }, (), _>(device, (from, to));
        }
        let mut hidden = Hidden::new();
        for tile in 0..row_tiles {
            let rows = contramap::<Rows, { Transport::Tdma }, (), _>(device, Hbm::<Chip, m![PackedCap / 256, GroupTile, Row, Width]>::view_as(input
                    .view())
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

        let mut packed = Packed::new();
        for tile in 0..row_tiles {
            let rows = contramap::<Rows, { Transport::Tdma }, (), _>(device, (input, tile));
            let to = Hbm::<Chip, m![PackedCap / 256, GroupTile, Row, Width]>::view_mut_as(
                packed.view_mut(),
            )
            .tile::<m![PackedCap / 256], 1, PackedTileMut>(tile);
            contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), to));
        }
        packed
    }
}

/// Each row's mean of squares and the epsilon, in every slice that holds a part of its features.
fn mean_square(device: &mut Device, rows: &Rows) -> RowsMean {
    type Slices = m![GroupTile % 8, Width / 168];
    type Reduced = <Slices as SliceReduce<Width, Broadcast<168>>>::Reduced;
    let mean: Dm<TileCluster, Reduced, m![Row], f32> = reduce(
        device,
        Reduce::<
            { Monoid::Sum },
            Dm<TileCluster, Reduced, m![Row], f32>,
            Along<
                Width,
                Packets<m![Row, Width % 168 / 8], m![Width % 168 % 8]>,
                m![Row],
                Turned<m![Row / 2], m![Row % 2]>,
                Everywhere,
            >,
        >::on(
            |x| x.narrow().square(),
            |sum| {
                sum.div(const { Width::SIZE as f32 })
                    .pad()
                    .plus(const { EPSILON / 32.0 })
            },
        ),
        rows.view(),
    );
    // SAFETY: every slice of a row's group holds its mean.
    unsafe { mean.reshape() }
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
    // SAFETY: row tiles are contiguous.
    unsafe {
        rows.view()
            .reshape::<Chip, m![Groups / GroupTile, GroupTile, Width / 168, Row, Width % 168]>()
    }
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
    // SAFETY: row tiles are contiguous.
    unsafe {
        heads
            .view_mut()
            .reshape::<Chip, m![Lead, KeyGroups / GroupTile, GroupTile, { Rest }]>()
    }
    .tile::<m![KeyGroups / GroupTile], 1, _>(tile)
}
