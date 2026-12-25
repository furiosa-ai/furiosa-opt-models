//! 1-cluster (`m![1]`, 256-slice) utility ops for 4-PE half-chip Qwen3-TTS serving:
//! `GatherPe4`, `AddPe4`, `FrameRowsPe4`, `FrameRowsPe4FromCodes`, `FirstSamplerPe4`,
//! `SingleLinear1024Pe4`, and `TextProjPe4`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{CodecRows, Talked, Text, TextInner, TextWidth};
use super::talker::TalkBatch32;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::vector::Silu as _;
use crate::tensor::axis::Sixteen;
use crate::tensor::cache::Block;
use crate::tensor::mapping::Rows as RowLayout;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

axes![
    Tile32 = 32,
    Half1024 = 1024,
    TwoHalves = 2,
    EightGroups = 8,
    Lanes256 = 256,
    Lanes8 = 8,
    FirstGroups8 = 8,
    Picks32 = 512
];

const _: () = assert!(
    Talked::SIZE == 3072
        && Talked::SIZE / 384 == FirstGroups8::SIZE
        && TalkBatch32::SIZE * FirstGroups8::SIZE == 256
);
const _: () = assert!(Picks32::SIZE == Sixteen::SIZE * TalkBatch32::SIZE);
const _: () = assert!(Sixteen::SIZE == TwoHalves::SIZE * EightGroups::SIZE);
const _: () = assert!(TalkBatch32::SIZE == TwoHalves::SIZE * Block::SIZE);
const _: () = assert!(Text::SIZE * 2 == (1 << 12));

/// Number of 256-row gather chunks in `16 * R` picks (`R / 16` for `R in {16, 32, 128}`).
#[derive(Clone, Debug)]
pub struct GatherChunksAxis<R>(PhantomData<R>);
impl<R: AxisName> AxisName for GatherChunksAxis<R> {
    const NAME: Ident = Ident::new("GatherChunks");
    const SIZE: usize = {
        assert!(
            R::SIZE >= 16
                && R::SIZE <= 128
                && R::SIZE.is_multiple_of(16)
                && Lanes256::SIZE.is_multiple_of(R::SIZE)
        );
        R::SIZE / 16
    };
}
pub type GatherChunks<R> = Symbol<GatherChunksAxis<R>>;

/// Codebook groups gathered per 256-slice chunk (`256 / R`: `16`, `8`, or `2`).
#[derive(Clone, Debug)]
pub struct GroupsPerChunkAxis<R>(PhantomData<R>);
impl<R: AxisName> AxisName for GroupsPerChunkAxis<R> {
    const NAME: Ident = Ident::new("GroupsPerChunk");
    const SIZE: usize = {
        assert!(R::SIZE >= 16 && R::SIZE <= 128 && Lanes256::SIZE.is_multiple_of(R::SIZE));
        Lanes256::SIZE / R::SIZE
    };
}
pub type GroupsPerChunk<R> = Symbol<GroupsPerChunkAxis<R>>;

/// Number of 32-row tiles in `R`.
#[derive(Clone, Debug)]
pub struct RowTiles32Axis<R>(PhantomData<R>);
impl<R: AxisName> AxisName for RowTiles32Axis<R> {
    const NAME: Ident = Ident::new("RowTiles32");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(Tile32::SIZE));
        R::SIZE / Tile32::SIZE
    };
}
pub type Tiles32<R> = Symbol<RowTiles32Axis<R>>;

/// 1/16th of an input width (`OutBlocks=16 x InParts=16 = 256` slices on 1 cluster).
#[derive(Clone, Debug)]
pub struct SixteenthAxis<A>(PhantomData<A>);
impl<A: AxisName> AxisName for SixteenthAxis<A> {
    const NAME: Ident = Ident::new("SixteenthAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(16));
        A::SIZE / 16
    };
}
pub type SixteenthOf<A> = Symbol<SixteenthAxis<A>>;

/// 1-cluster (`m![1]`) row gather by byte offsets, mirroring `ops::index::gather::Gather` without
/// `m![1 # 2]` dual-cluster padding.
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct GatherPe4;

type SelectedPe4<Chips, W, R, D> =
    DmTensor<D, Chips, m![1], m![{ RowLayout<R>::Lanes } # 256], m![W]>;
type IndicesPe4<Chips, R> = HbmTensor<i32, Chips, m![{ RowLayout<R>::Lanes }]>;
type GroupsPe4<R> = RowLayout<R>::Groups;
type WritePe4<W, R> = RowLayout<R>::GroupMut<m![W]>;

impl<W: AxisName, R: M, D: MaterializableScalar, C: AxisName, Chips: M + 'static>
    Op<(
        &HbmTensor<D, Chips, m![{ R }, W]>,
        &HbmTensor<i32, Chips, m![C]>,
    )> for GatherPe4
{
    type Output = HbmTensor<D, Chips, m![C, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, offsets): (
            &HbmTensor<D, Chips, m![{ R }, W]>,
            &HbmTensor<i32, Chips, m![C]>,
        ),
    ) -> Self::Output {
        if const { <GroupsPe4<C> as M>::SIZE == 1 } {
            let selected: SelectedPe4<Chips, W, C, D> = input
                .gather::<R, m![W]>()
                .by_byte_offsets(offsets)
                .to_dm(&mut device.tdma);
            selected.to_hbm(&mut device.tdma)
        } else {
            let mut output = HbmTensor::new();
            for group in 0..<GroupsPe4<C> as M>::SIZE {
                let mut index: IndicesPe4<Chips, C> = HbmTensor::new();
                offsets
                    .view()
                    .tile::<GroupsPe4<C>, 1, m![{ RowLayout<C>::Selected }, { RowLayout<C>::Lanes }]>(
                        group,
                    )
                    .to_hbm_view(&mut device.tdma, index.view_mut());
                let selected: SelectedPe4<Chips, W, C, D> = input
                    .gather::<R, m![W]>()
                    .by_byte_offsets(&index)
                    .to_dm(&mut device.tdma);
                selected.view().to_hbm_view(
                    &mut device.tdma,
                    output
                        .view_mut()
                        .tile::<GroupsPe4<C>, 1, WritePe4<W, C>>(group),
                );
            }
            output
        }
    }
}

/// 1-cluster (`m![1]`, 256-slice) FP32-accumulated BF16 elementwise add `[R, Text] + [R, Text]`.
/// Requires `R <= 128` (`R * 8 <= 1024` FP32 = `4 KB` VRF per slice).
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct AddPe4;

impl<R: AxisName>
    Op<(
        &HbmTensor<bf16, Chip, m![R, Text]>,
        &HbmTensor<bf16, Chip, m![R, Text]>,
    )> for AddPe4
{
    type Output = HbmTensor<bf16, Chip, m![R, Text]>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &HbmTensor<bf16, Chip, m![R, Text]>,
            &HbmTensor<bf16, Chip, m![R, Text]>,
        ),
    ) -> Self::Output {
        const { assert!(R::SIZE <= 128) };
        let lhs_dm: DmTensor<bf16, Chip, m![1], m![Text / 8], m![R, Text % 8]> =
            lhs.to_dm(&mut device.tdma);
        let rhs_dm: DmTensor<bf16, Chip, m![1], m![Text / 8], m![R, Text % 8]> =
            rhs.to_dm(&mut device.tdma);
        let rhs_vrf: VrfTensor<f32, Chip, m![1], m![Text / 8], m![R, Text % 8]> = device
            .sub
            .begin(rhs_dm.view())
            .fetch::<m![R], m![Text % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![R], m![Text % 8]>()
            .to_vrf();
        let sum_dm: DmTensor<bf16, Chip, m![1], m![Text / 8], m![R, Text % 8]> = device
            .main
            .begin(lhs_dm.view())
            .fetch::<m![R], m![Text % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![R], m![Text % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R, Text % 8 / 4], m![Text % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &rhs_vrf)
            .vector_widen_concat::<m![R], m![Text % 8]>()
            .vector_final()
            .cast::<bf16, m![Text % 8 # 16]>()
            .commit_trim::<m![Text % 8]>()
            .commit();
        sum_dm.to_hbm(&mut device.tdma)
    }
}

fn frame_rows_pe4_with_chunks<R: AxisName>(
    device: &mut Device,
    codecs: &HbmTensor<bf16, Chip, m![CodecRows, Text]>,
    texts: &HbmTensor<bf16, Chip, m![R, Text]>,
    mut chunk_idx: impl FnMut(&mut Device, usize) -> HbmTensor<i32, Chip, m![Lanes256]>,
) -> HbmTensor<bf16, Chip, m![R, Text]> {
    const { assert!(R::SIZE <= 128) };
    let mut acc: DmTensor<f32, Chip, m![1], m![Text / 8], m![R, Text % 8]> = DmTensor::new();
    #[unroll]
    for chunk in 0..GatherChunksAxis::<R>::SIZE {
        let idx = chunk_idx(device, chunk);
        let sel_1d: DmTensor<bf16, Chip, m![1], m![Lanes256], m![Text]> = codecs
            .gather::<m![CodecRows], m![Text]>()
            .by_byte_offsets(&idx)
            .to_dm(&mut device.tdma);
        // SAFETY: `Lanes256 == GroupsPerChunk<R> * R`.
        let selected: DmTensor<bf16, Chip, m![1], m![{ GroupsPerChunk<R> }, R], m![Text]> =
            unsafe { sel_1d.reshape() };
        let g_all_dm: DmTensor<
            bf16,
            Chip,
            m![1],
            m![Text / 8],
            m![{ GroupsPerChunk<R> }, R, Text % 8],
        > = selected.to_dm(&mut device.tdma);
        drop(selected);
        #[unroll]
        for lg in 0..GroupsPerChunkAxis::<R>::SIZE {
            let group = chunk * GroupsPerChunkAxis::<R>::SIZE + lg;
            // SAFETY: tiling outermost `GroupsPerChunk<R>` to 1 leaves contiguous `[R, Text % 8]`.
            let g_view: DmTensorView<'_, bf16, Chip, m![1], m![Text / 8], m![R, Text % 8]> = unsafe {
                g_all_dm
                    .view()
                    .tile::<m![{ GroupsPerChunk<R> }], 1, m![
                        { GroupsPerChunk<R> } = 1 # ({ GroupsPerChunk<R> }),
                        R,
                        Text % 8
                    ]>(lg)
                    .reshape()
            };
            acc = if group == 0 {
                device
                    .main
                    .begin(g_view)
                    .fetch::<m![R], m![Text % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![R], m![Text % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![Text % 8]>()
                    .commit()
            } else {
                let prev_vrf: VrfTensor<f32, Chip, m![1], m![Text / 8], m![R, Text % 8]> = device
                    .sub
                    .begin(acc.view())
                    .fetch::<m![R], m![Text % 8]>()
                    .collect::<m![R], m![Text % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(g_view)
                    .fetch::<m![R], m![Text % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![R], m![Text % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![R, Text % 8 / 4], m![Text % 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, &prev_vrf)
                    .vector_widen_concat::<m![R], m![Text % 8]>()
                    .vector_final()
                    .commit_trim::<m![Text % 8]>()
                    .commit()
            };
        }
    }
    let sum_dm: DmTensor<bf16, Chip, m![1], m![Text / 8], m![R, Text % 8]> = device
        .main
        .begin(acc.view())
        .fetch::<m![R], m![Text % 8]>()
        .collect::<m![R], m![Text % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Text % 8 # 16]>()
        .commit_trim::<m![Text % 8]>()
        .commit();
    let text_dm: DmTensor<bf16, Chip, m![1], m![Text / 8], m![R, Text % 8]> =
        texts.to_dm(&mut device.tdma);
    let text_vrf: VrfTensor<f32, Chip, m![1], m![Text / 8], m![R, Text % 8]> = device
        .sub
        .begin(text_dm.view())
        .fetch::<m![R], m![Text % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R], m![Text % 8]>()
        .to_vrf();
    let out_dm: DmTensor<bf16, Chip, m![1], m![Text / 8], m![R, Text % 8]> = device
        .main
        .begin(sum_dm.view())
        .fetch::<m![R], m![Text % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R], m![Text % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, Text % 8 / 4], m![Text % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &text_vrf)
        .vector_widen_concat::<m![R], m![Text % 8]>()
        .vector_final()
        .cast::<bf16, m![Text % 8 # 16]>()
        .commit_trim::<m![Text % 8]>()
        .commit();
    out_dm.to_hbm(&mut device.tdma)
}

fn frame_rows_pe4_from_offsets<R: AxisName, Picks: AxisName>(
    device: &mut Device,
    codecs: &HbmTensor<bf16, Chip, m![CodecRows, Text]>,
    offsets: &HbmTensor<i32, Chip, m![Picks]>,
    texts: &HbmTensor<bf16, Chip, m![R, Text]>,
) -> HbmTensor<bf16, Chip, m![R, Text]> {
    const { assert!(Picks::SIZE == Sixteen::SIZE * R::SIZE && R::SIZE <= 128) };
    // SAFETY: `Picks == GatherChunks<R> * Lanes256`.
    let offsets_chunked: HbmTensorView<'_, i32, Chip, m![{ GatherChunks<R> }, Lanes256]> =
        unsafe { offsets.view().reshape() };
    frame_rows_pe4_with_chunks::<R>(device, codecs, texts, |device, chunk| {
        let mut idx: HbmTensor<i32, Chip, m![Lanes256]> = HbmTensor::new();
        offsets_chunked
            .tile::<m![{ GatherChunks<R> }], 1, m![
                { GatherChunks<R> } = 1 # ({ GatherChunks<R> }),
                Lanes256
            ]>(chunk)
            .to_hbm_view(&mut device.tdma, idx.view_mut());
        idx
    })
}

/// 1-cluster (`m![1]`, 256-slice) single-launch gather + FP32 sum of 16 codebook rows (rounded
/// once to BF16) + text residual add. Requires `R <= 128`.
#[derive(DeviceSend)]
pub struct FrameRowsPe4<'a, R: AxisName, Picks: AxisName> {
    pub codecs: &'a HbmTensor<bf16, Chip, m![CodecRows, Text]>,
    pub marker: PhantomData<(R, Picks)>,
}

impl<X, R: AxisName, Picks: AxisName> !Op<X> for FrameRowsPe4<'_, R, Picks> {}

impl<'x, R: AxisName, Picks: AxisName, E>
    Module<
        (
            &'x HbmTensor<i32, Chip, m![Picks]>,
            &'x HbmTensor<bf16, Chip, m![R, Text]>,
        ),
        E,
        &mut (),
    > for FrameRowsPe4<'_, R, Picks>
{
    type Output = HbmTensor<bf16, Chip, m![R, Text]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (offsets, texts): (
            &'x HbmTensor<i32, Chip, m![Picks]>,
            &'x HbmTensor<bf16, Chip, m![R, Text]>,
        ),
    ) -> Self::Output {
        frame_rows_pe4_from_offsets::<R, Picks>(device, self.codecs, offsets, texts)
    }
}

/// 1-cluster (`m![1]`, 256-slice) zero-host-sync codebook gather + FP32 sum + text add directly
/// from contiguous device-resident `codes: [16, 32]` (`firsts` in row 0, `pred_codes` in rows 1..16):
/// - Clamps codes to `[0, group_max]` and computes byte offsets `(codec_row(g) + code) << 12` on
///   device directly into 256-lane gather index buffers (zero intermediate HBM copies!).
/// - `FrameRowsPe4FromCodes` gathers all 32 slots (`2` chunks of `256` rows) into `[32, 2048]`.
/// - `FrameRowsPe4FromCodes16` gathers slots `0..16` (`1` chunk of `256` rows) into `[16, 2048]`,
///   halving gather + sum latency for `B <= 16` (`active_waves <= 2`).
#[derive(DeviceSend)]
pub struct FrameRowsPe4FromCodes<'a> {
    pub codecs: &'a HbmTensor<bf16, Chip, m![CodecRows, Text]>,
    pub group_bases: &'a HbmTensor<i32, Chip, m![Sixteen, 1 # 8]>,
    pub group_max: &'a HbmTensor<i32, Chip, m![Sixteen, 1 # 8]>,
}

impl<X> !Op<X> for FrameRowsPe4FromCodes<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<i32, Chip, m![Sixteen, TalkBatch32]>,
            &'x HbmTensor<bf16, Chip, m![TalkBatch32, Text]>,
        ),
        E,
        &mut (),
    > for FrameRowsPe4FromCodes<'_>
{
    type Output = HbmTensor<bf16, Chip, m![TalkBatch32, Text]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (codes, texts): (
            &'x HbmTensor<i32, Chip, m![Sixteen, TalkBatch32]>,
            &'x HbmTensor<bf16, Chip, m![TalkBatch32, Text]>,
        ),
    ) -> Self::Output {
        type ChunkSlices = m![[EightGroups, TalkBatch32 / 8] # 256];

        // SAFETY: `Sixteen == TwoHalves * EightGroups` (`16 == 2 * 8`).
        let codes_chunks: HbmTensorView<'_, i32, Chip, m![TwoHalves, EightGroups, TalkBatch32]> =
            unsafe { codes.view().reshape() };
        let bases_chunks: HbmTensorView<'_, i32, Chip, m![TwoHalves, EightGroups, 1 # 8]> =
            unsafe { self.group_bases.view().reshape() };
        let max_chunks: HbmTensorView<'_, i32, Chip, m![TwoHalves, EightGroups, 1 # 8]> =
            unsafe { self.group_max.view().reshape() };

        frame_rows_pe4_with_chunks::<TalkBatch32>(device, self.codecs, texts, |device, chunk| {
            // SAFETY: tiling outermost `TwoHalves` to 1 leaves contiguous `[EightGroups, ...]`.
            let c_view: HbmTensorView<'_, i32, Chip, m![EightGroups, TalkBatch32]> = unsafe {
                codes_chunks
                    .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, EightGroups, TalkBatch32]>(
                        chunk,
                    )
                    .reshape()
            };
            let b_view: HbmTensorView<'_, i32, Chip, m![EightGroups, 1 # 8]> = unsafe {
                bases_chunks
                    .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, EightGroups, 1 # 8]>(chunk)
                    .reshape()
            };
            let m_view: HbmTensorView<'_, i32, Chip, m![EightGroups, 1 # 8]> = unsafe {
                max_chunks
                    .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, EightGroups, 1 # 8]>(chunk)
                    .reshape()
            };
            let codes_dm: DmTensor<i32, Chip, m![1], ChunkSlices, m![TalkBatch32 % 8]> =
                c_view.to_dm(&mut device.tdma);
            let bases_dm: DmTensor<i32, Chip, m![1], ChunkSlices, m![1 # 8]> =
                b_view.to_dm(&mut device.tdma);
            let max_dm: DmTensor<i32, Chip, m![1], ChunkSlices, m![1 # 8]> =
                m_view.to_dm(&mut device.tdma);
            let max_vrf: VrfTensor<i32, Chip, m![1], ChunkSlices, m![1 # 8]> = device
                .sub
                .begin(max_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let bases_vrf: VrfTensor<i32, Chip, m![1], ChunkSlices, m![1 # 8]> = device
                .sub
                .begin(bases_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let clamped_dm: DmTensor<i32, Chip, m![1], ChunkSlices, m![TalkBatch32 % 8]> = device
                .main
                .begin(codes_dm.view())
                .fetch::<m![1], m![TalkBatch32 % 8]>()
                .collect::<m![1], m![TalkBatch32 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpI32::Min, &max_vrf)
                .vector_clip(ClipBinaryOpI32::Max, 0i32)
                .vector_final()
                .commit_trim::<m![TalkBatch32 % 8]>()
                .commit();
            let offsets_dm: DmTensor<i32, Chip, m![1], ChunkSlices, m![TalkBatch32 % 8]> = device
                .main
                .begin(clamped_dm.view())
                .fetch::<m![1], m![TalkBatch32 % 8]>()
                .collect::<m![1], m![TalkBatch32 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, &bases_vrf)
                .vector_fxp(FxpBinaryOp::LeftShift, 12)
                .vector_final()
                .commit_trim::<m![TalkBatch32 % 8]>()
                .commit();
            let offsets_2d: HbmTensor<i32, Chip, m![EightGroups, TalkBatch32]> =
                offsets_dm.to_hbm(&mut device.tdma);
            // SAFETY: `EightGroups * TalkBatch32 == 8 * 32 == 256 == Lanes256`.
            unsafe { offsets_2d.reshape() }
        })
    }
}

/// 16-slot (`active_waves <= 2`) fast path of [`FrameRowsPe4FromCodes`]: gathers only slots `0..16`
/// in ONE 256-row chunk (`16 * 16 = 256`) and writes `[16, 2048]` directly into staging.
#[derive(DeviceSend)]
pub struct FrameRowsPe4FromCodes16<'a> {
    pub codecs: &'a HbmTensor<bf16, Chip, m![CodecRows, Text]>,
    pub group_bases: &'a HbmTensor<i32, Chip, m![Sixteen, 1 # 8]>,
    pub group_max: &'a HbmTensor<i32, Chip, m![Sixteen, 1 # 8]>,
}

impl<X> !Op<X> for FrameRowsPe4FromCodes16<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<i32, Chip, m![Sixteen, TalkBatch32]>,
            &'x HbmTensor<bf16, Chip, m![Block, Text]>,
        ),
        E,
        &mut (),
    > for FrameRowsPe4FromCodes16<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Block, Text]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (codes, texts): (
            &'x HbmTensor<i32, Chip, m![Sixteen, TalkBatch32]>,
            &'x HbmTensor<bf16, Chip, m![Block, Text]>,
        ),
    ) -> Self::Output {
        type CodeSlices16 = m![[Sixteen, Block / 8] # 256];

        frame_rows_pe4_with_chunks::<Block>(device, self.codecs, texts, |device, _chunk| {
            // SAFETY: `TalkBatch32 == TwoHalves * Block` (`32 == 2 * 16`).
            let codes_2x16: HbmTensorView<'_, i32, Chip, m![Sixteen, TwoHalves, Block]> =
                unsafe { codes.view().reshape() };
            let codes_16 =
                codes_2x16.tile::<m![TwoHalves], 1, m![Sixteen, TwoHalves = 1 # 2, Block]>(0);
            let codes_dm: DmTensor<i32, Chip, m![1], CodeSlices16, m![Block % 8]> =
                codes_16.to_dm(&mut device.tdma);
            let bases_dm: DmTensor<i32, Chip, m![1], CodeSlices16, m![1 # 8]> =
                self.group_bases.to_dm(&mut device.tdma);
            let max_dm: DmTensor<i32, Chip, m![1], CodeSlices16, m![1 # 8]> =
                self.group_max.to_dm(&mut device.tdma);
            let max_vrf: VrfTensor<i32, Chip, m![1], CodeSlices16, m![1 # 8]> = device
                .sub
                .begin(max_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let bases_vrf: VrfTensor<i32, Chip, m![1], CodeSlices16, m![1 # 8]> = device
                .sub
                .begin(bases_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let clamped_dm: DmTensor<i32, Chip, m![1], CodeSlices16, m![Block % 8]> = device
                .main
                .begin(codes_dm.view())
                .fetch::<m![1], m![Block % 8]>()
                .collect::<m![1], m![Block % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpI32::Min, &max_vrf)
                .vector_clip(ClipBinaryOpI32::Max, 0i32)
                .vector_final()
                .commit_trim::<m![Block % 8]>()
                .commit();
            let offsets_dm: DmTensor<i32, Chip, m![1], CodeSlices16, m![Block % 8]> = device
                .main
                .begin(clamped_dm.view())
                .fetch::<m![1], m![Block % 8]>()
                .collect::<m![1], m![Block % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, &bases_vrf)
                .vector_fxp(FxpBinaryOp::LeftShift, 12)
                .vector_final()
                .commit_trim::<m![Block % 8]>()
                .commit();
            let offsets_2d: HbmTensor<i32, Chip, m![Sixteen, Block]> =
                offsets_dm.to_hbm(&mut device.tdma);
            // SAFETY: `Sixteen * Block == 16 * 16 == 256 == Lanes256`.
            unsafe { offsets_2d.reshape() }
        })
    }
}

type FirstSlices = m![TalkBatch32, Talked / 384];
type FirstPart = m![Talked % 384];
type FirstRedAll = m![TalkBatch32, FirstGroups8];
type FirstRedOne = m![TalkBatch32, 1 # 8];

/// Exact full 23-bit FP32 argmax over `3072` tokens (`32 slots x 8 slices`), breaking ties by
/// smallest token index (`largest rank = 3071 - tok`). Returns `picked_rank` replicated across
/// all 8 slices per slot (`FirstRedAll`).
fn argmax_f32_rank(
    device: &mut Device,
    scores: &DmTensor<f32, Chip, m![1], FirstSlices, FirstPart>,
    ranks_dm: &DmTensor<i32, Chip, m![1], FirstSlices, FirstPart>,
) -> DmTensor<i32, Chip, m![1], FirstRedAll, m![1 # 8]> {
    use BitReq::{Ignore, One, Zero};

    let is_eq = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let not_eq = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

    let max_val_all: DmTensor<f32, Chip, m![1], FirstRedAll, m![1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
        .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
        .vector_intra_slice_reduce::<Talked, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<FirstRedAll, m![1]>(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: `FirstGroups8 == Talked / 384 == 8`.
    let max_val_dm: DmTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> =
        unsafe { max_val_all.reshape() };
    let max_val_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> = device
        .sub
        .begin(max_val_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let diff_dm: DmTensor<f32, Chip, m![1], FirstSlices, FirstPart> = device
        .main
        .begin(scores.view())
        .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
        .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &max_val_vrf)
        .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
        .vector_final()
        .commit_trim::<m![Talked % 8]>()
        .commit();
    let ranks_vrf: VrfTensor<i32, Chip, m![1], FirstSlices, FirstPart> = device
        .sub
        .begin(ranks_dm.view())
        .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
        .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
        .to_vrf();
    device
        .main
        .begin(diff_dm.view())
        .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
        .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0.0f32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(not_eq, -1i32))
        .vector_fxp(FxpBinaryOp::AddFxp, Branched::rf(is_eq, &ranks_vrf))
        .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
        .vector_intra_slice_reduce::<Talked, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<FirstRedAll, m![1]>(InterSliceReduceOpI32::Max)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// 256/256-slice on-device first-codebook sampler (`32 slots x 8 slices = 256 slices`, `384`
/// tokens/slice for exact `Talked::SIZE = 3072`):
/// - Exact `mask_eos` (`eos_one_hot * eos_bias[slot]`)
/// - Exact HuggingFace/vLLM repetition penalty (`v / rp` if `v >= 0` else `v * rp` for seen tokens)
/// - Exact full-FP32 greedy (`k_steps == 1`), exact Top-K (`2..3071`) via 19-step 3-dispatch binary
///   search + 1-dispatch `-ln(-ln(u))` Gumbel-Max + full-FP32 argmax, or full-vocab (`k_steps >= 3072`)
/// - In-place `seen_mask[slot, picked] = 1.0` update on device gated by `slot_active[slot]`
/// - Emits `firsts: HbmTensor<i32, Chip, m![TalkBatch32]>` ready for `FastPredictorPe4Launch`.
#[derive(DeviceSend)]
pub struct FirstSamplerPe4<'a> {
    pub ranks: &'a HbmTensor<i32, Chip, m![Talked]>,
    pub salts: &'a HbmTensor<i32, Chip, m![Talked]>,
    pub eos_one_hot: &'a HbmTensor<bf16, Chip, m![Talked]>,
}

impl<X> !Op<X> for FirstSamplerPe4<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
            &'x HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1 # 8]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32, Lanes8]>,
        ),
        E,
        &mut HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
    > for FirstSamplerPe4<'_>
{
    type Output = HbmTensor<i32, Chip, m![TalkBatch32]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        seen_mask: &mut HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
        (
            logits,
            eos_bias,
            slot_active,
            inv_temp,
            rp_pos_delta,
            rp_neg_delta,
            k_steps,
            max_lt,
            seeds,
        ): (
            &'x HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
            &'x HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1 # 8]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32, Lanes8]>,
        ),
    ) -> Self::Output {
        use BitReq::{Ignore, One, Zero};

        let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        let non_neg = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
        let zero = TagGuard::matches([Ignore, One, Ignore, Ignore]);

        let logits_dm: DmTensor<bf16, Chip, m![1], FirstSlices, FirstPart> =
            logits.to_dm(&mut device.tdma);
        let seen_dm: DmTensor<bf16, Chip, m![1], FirstSlices, FirstPart> =
            seen_mask.to_dm(&mut device.tdma);
        let ranks_dm: DmTensor<i32, Chip, m![1], FirstSlices, FirstPart> =
            self.ranks.to_dm(&mut device.tdma);
        let eos_oh_dm: DmTensor<bf16, Chip, m![1], FirstSlices, FirstPart> =
            self.eos_one_hot.to_dm(&mut device.tdma);
        let eos_bias_dm: DmTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> =
            eos_bias.to_dm(&mut device.tdma);
        let slot_active_dm: DmTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> =
            slot_active.to_dm(&mut device.tdma);
        let rp_pos_dm: DmTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> =
            rp_pos_delta.to_dm(&mut device.tdma);
        let rp_neg_dm: DmTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> =
            rp_neg_delta.to_dm(&mut device.tdma);
        let k_steps_val = k_steps.extent::<m![3073]>();

        // 1) Apply `mask_eos` (`eos_bias[slot]` at `eos_id`, `0.0` elsewhere).
        let eos_add_dm: DmTensor<f32, Chip, m![1], FirstSlices, FirstPart> = {
            let eos_bias_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> = device
                .sub
                .begin(eos_bias_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            device
                .main
                .begin(eos_oh_dm.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &eos_bias_vrf)
                .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_final()
                .commit_trim::<m![Talked % 8]>()
                .commit()
        };
        let logits_masked_dm: DmTensor<f32, Chip, m![1], FirstSlices, FirstPart> = {
            let eos_add_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, FirstPart> = device
                .sub
                .begin(eos_add_dm.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .to_vrf();
            device
                .main
                .begin(logits_dm.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &eos_add_vrf)
                .vector_final()
                .commit_trim::<m![Talked % 8]>()
                .commit()
        };

        // 2) Exact HuggingFace/vLLM repetition penalty in 1 fused stash dispatch:
        //    `logit_pen = v + v * (v < 0 ? rp - 1 : 1/rp - 1) * seen`.
        let logit_pen_dm: DmTensor<f32, Chip, m![1], FirstSlices, FirstPart> = {
            let seen_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, FirstPart> = device
                .sub
                .begin(seen_dm.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .to_vrf();
            let rp_pos_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> = device
                .sub
                .begin(rp_pos_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let rp_neg_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> = device
                .sub
                .begin(rp_neg_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            device
                .main
                .begin(logits_masked_dm.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0.0f32),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_stash()
                .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    Branched::rf(neg, &rp_neg_vrf),
                )
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul1),
                    Branched::rf(non_neg, &rp_pos_vrf),
                )
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Fma), &seen_vrf)
                .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, Stash)
                .vector_final()
                .commit_trim::<m![Talked % 8]>()
                .commit()
        };

        // 3) Pick winning rank (`3071 - picked_tok`, replicated across all 8 slices per slot):
        //    - Greedy (`k_steps <= 1`): exact full-FP32 argmax with smallest-token tie-break.
        //    - Top-K (`2..3071`): order-preserving `i32` keys + 19-step 3-dispatch binary search +
        //      `-ln(-ln(u))` Gumbel-Max + exact full-FP32 argmax.
        //    - Full-vocab (`k_steps >= 3072`): `-ln(-ln(u))` Gumbel-Max + exact full-FP32 argmax.
        let picked_rank_all: DmTensor<i32, Chip, m![1], FirstRedAll, m![1 # 8]> = if k_steps_val
            <= 1
        {
            argmax_f32_rank(device, &logit_pen_dm, &ranks_dm)
        } else {
            let mask_bias: DmTensor<f32, Chip, m![1], FirstSlices, FirstPart> = if k_steps_val
                < Talked::SIZE
            {
                // Order-preserving `i32` keys in `[-0x3FC0_0000, +0x3FBF_FBFF]`:
                // top 19 bits of FP32 order key in `[30:12]`, rank `3071 - tok` in `[11:0]`.
                let keys: DmTensor<i32, Chip, m![1], FirstSlices, FirstPart> = {
                    let ranks_vrf: VrfTensor<i32, Chip, m![1], FirstSlices, FirstPart> = device
                        .sub
                        .begin(ranks_dm.view())
                        .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                        .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                        .to_vrf();
                    device
                        .main
                        .begin(logit_pen_dm.view())
                        .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                        .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Less(0.0f32),
                            Cmp::Equal(0.0f32),
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_reinterpret::<i32>()
                        .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x7fff_ffff))
                        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(zero, 0))
                        .vector_fxp(FxpBinaryOp::ArithRightShift, 13)
                        .vector_fxp(FxpBinaryOp::LeftShift, 12)
                        .vector_clip(ClipBinaryOpI32::AddFxp, &ranks_vrf)
                        .vector_final()
                        .commit_trim::<m![Talked % 8]>()
                        .commit()
                };
                let max_lt_dm: DmTensor<i32, Chip, m![1], FirstSlices, m![1 # 8]> =
                    max_lt.to_dm(&mut device.tdma);
                let max_lt_vrf: VrfTensor<i32, Chip, m![1], FirstSlices, m![1 # 8]> = device
                    .sub
                    .begin(max_lt_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let mut lo_dm: DmTensor<i32, Chip, m![1], FirstSlices, m![1 # 8]> = device
                    .main
                    .begin(max_lt_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                    .vector_fxp(FxpBinaryOp::AddFxp, -0x4000_0000i32)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();

                macro_rules! bsearch_step_384 {
                            ($bit:literal) => {{
                                const BIT: i32 = $bit;
                                const STEP: i32 = 1i32 << $bit;
                                let mid_dm: DmTensor<i32, Chip, m![1], FirstSlices, m![1 # 8]> =
                                    device
                                        .main
                                        .begin(lo_dm.view())
                                        .fetch::<m![1], m![1 # 8]>()
                                        .collect::<m![1], m![1 # 8]>()
                                        .vector_init()
                                        .vector_intra_slice_tag(TagMode::Zero)
                                        .vector_fxp(FxpBinaryOp::AddFxp, STEP)
                                        .vector_final()
                                        .commit_trim::<m![1 # 8]>()
                                        .commit();
                                let mid_vrf: VrfTensor<i32, Chip, m![1], FirstSlices, m![1 # 8]> =
                                    device
                                        .sub
                                        .begin(mid_dm.view())
                                        .fetch::<m![1], m![1 # 8]>()
                                        .collect::<m![1], m![1 # 8]>()
                                        .to_vrf();
                                let lt_red: DmTensor<i32, Chip, m![1], FirstRedAll, m![1 # 8]> =
                                    device
                                        .main
                                        .begin(keys.view())
                                        .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                                        .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                                        .vector_init()
                                        .vector_intra_slice_tag(TagMode::Zero)
                                        .vector_fxp(FxpBinaryOp::SubFxp, &mid_vrf)
                                        .vector_fxp(FxpBinaryOp::LogicRightShift, 31)
                                        .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
                                        .vector_intra_slice_reduce::<Talked, m![1], m![1 # 4]>(
                                            IntraSliceReduceOpI32::AddSat,
                                        )
                                        .vector_widen_pad::<m![1 # 8]>()
                                        .vector_inter_slice_reduce::<FirstRedAll, m![1]>(
                                            InterSliceReduceOpI32::Add,
                                        )
                                        .vector_final()
                                        .commit_trim::<m![1 # 8]>()
                                        .commit();
                                // SAFETY: `FirstGroups8 == Talked / 384 == 8`.
                                let lt_dm: DmTensor<i32, Chip, m![1], FirstSlices, m![1 # 8]> =
                                    unsafe { lt_red.reshape() };
                                lo_dm = device
                                    .main
                                    .begin(lt_dm.view())
                                    .fetch::<m![1], m![1 # 8]>()
                                    .collect::<m![1], m![1 # 8]>()
                                    .vector_init()
                                    .vector_intra_slice_tag(TagMode::Zero)
                                    .vector_fxp_with_mode(
                                        FxpBinaryOp::SubFxp,
                                        BinaryArgMode::Mode10,
                                        &max_lt_vrf,
                                    )
                                    .vector_fxp(FxpBinaryOp::ArithRightShift, 31)
                                    .vector_fxp(FxpBinaryOp::LeftShift, BIT)
                                    .vector_clip(ClipBinaryOpI32::AddFxp, &mid_vrf)
                                    .vector_final()
                                    .commit_trim::<m![1 # 8]>()
                                    .commit();
                            }};
                        }
                bsearch_step_384!(30);
                bsearch_step_384!(29);
                bsearch_step_384!(28);
                bsearch_step_384!(27);
                bsearch_step_384!(26);
                bsearch_step_384!(25);
                bsearch_step_384!(24);
                bsearch_step_384!(23);
                bsearch_step_384!(22);
                bsearch_step_384!(21);
                bsearch_step_384!(20);
                bsearch_step_384!(19);
                bsearch_step_384!(18);
                bsearch_step_384!(17);
                bsearch_step_384!(16);
                bsearch_step_384!(15);
                bsearch_step_384!(14);
                bsearch_step_384!(13);
                bsearch_step_384!(12);

                let lo_vrf: VrfTensor<i32, Chip, m![1], FirstSlices, m![1 # 8]> = device
                    .sub
                    .begin(lo_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(keys.view())
                    .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                    .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxp, &lo_vrf)
                    .vector_fxp(FxpBinaryOp::LogicRightShift, 31)
                    .vector_fxp_to_fp(31)
                    .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1e30f32)
                    .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
                    .vector_final()
                    .commit_trim::<m![Talked % 8]>()
                    .commit()
            } else {
                device
                    .main
                    .begin(ranks_dm.view())
                    .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                    .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                    .vector_reinterpret::<f32>()
                    .vector_final()
                    .commit_trim::<m![Talked % 8]>()
                    .commit()
            };

            let salts_dm: DmTensor<i32, Chip, m![1], FirstSlices, FirstPart> =
                self.salts.to_dm(&mut device.tdma);
            let seeds_dm_l8: DmTensor<i32, Chip, m![1], FirstSlices, m![Lanes8]> =
                seeds.to_dm(&mut device.tdma);
            // SAFETY: `Lanes8 == Talked % 8 == 8` with identical value across all 8 lanes.
            let seeds_dm: DmTensor<i32, Chip, m![1], FirstSlices, m![Talked % 8]> =
                unsafe { seeds_dm_l8.reshape() };
            let seeds_vrf: VrfTensor<i32, Chip, m![1], FirstSlices, m![Talked % 8]> = device
                .sub
                .begin(seeds_dm.view())
                .fetch::<m![1], m![Talked % 8]>()
                .collect::<m![1], m![Talked % 8]>()
                .to_vrf();
            let mut h_dm: DmTensor<i32, Chip, m![1], FirstSlices, FirstPart> = device
                .main
                .begin(salts_dm.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, &seeds_vrf)
                .vector_final()
                .commit_trim::<m![Talked % 8]>()
                .commit();

            macro_rules! xorshift_step {
                ($op:expr, $shift:literal) => {
                    h_dm = device
                        .main
                        .begin(h_dm.view())
                        .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                        .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_stash()
                        .vector_logic($op, $shift)
                        .vector_logic(LogicBinaryOpI32::BitXor, Stash)
                        .vector_final()
                        .commit_trim::<m![Talked % 8]>()
                        .commit();
                };
            }
            // Two full xorshift32 rounds via 1-dispatch stash ops (`log <= 2` per dispatch).
            xorshift_step!(LogicBinaryOpI32::LeftShift, 13);
            xorshift_step!(LogicBinaryOpI32::LogicRightShift, 17);
            xorshift_step!(LogicBinaryOpI32::LeftShift, 5);
            xorshift_step!(LogicBinaryOpI32::LeftShift, 13);
            xorshift_step!(LogicBinaryOpI32::LogicRightShift, 17);
            xorshift_step!(LogicBinaryOpI32::LeftShift, 5);

            // Uniform `u in [2^-20, 1 - 2^-20]` -> `-ln(u) >= 1e-7` in 1 dispatch (prevents
            // hardware `Log(1 - eps) == 0` -> second `Log(0) == -inf` -> `+inf` / `NaN` argmax).
            let neg_ln_u_dm: DmTensor<f32, Chip, m![1], FirstSlices, FirstPart> = device
                .main
                .begin(h_dm.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0x007f_fff0i32)
                .vector_logic(LogicBinaryOpI32::BitOr, 0x3f80_0008i32)
                .vector_reinterpret::<f32>()
                .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, 1.0f32)
                .vector_fp_unary(FpUnaryOp::Log)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
                .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 1e-7f32)
                .vector_final()
                .commit_trim::<m![Talked % 8]>()
                .commit();

            let inv_t_dm: DmTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> =
                inv_temp.to_dm(&mut device.tdma);
            let inv_t_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> = device
                .sub
                .begin(inv_t_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let scaled_dm: DmTensor<f32, Chip, m![1], FirstSlices, FirstPart> = device
                .main
                .begin(logit_pen_dm.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_t_vrf)
                .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_final()
                .commit_trim::<m![Talked % 8]>()
                .commit();
            let scaled_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, FirstPart> = device
                .sub
                .begin(scaled_dm.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .to_vrf();
            let mask_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, FirstPart> = device
                .sub
                .begin(mask_bias.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .to_vrf();

            // 1-dispatch `-ln(-ln(u)) + scaled_logits + mask_bias`.
            let perturbed_dm: DmTensor<f32, Chip, m![1], FirstSlices, FirstPart> = device
                .main
                .begin(neg_ln_u_dm.view())
                .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
                .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
                .vector_fp_unary(FpUnaryOp::Log)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
                .vector_fp_binary(FpBinaryOp::AddF, &scaled_vrf)
                .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
                .vector_final()
                .commit_trim::<m![Talked % 8]>()
                .commit();

            argmax_f32_rank(device, &perturbed_dm, &ranks_dm)
        };

        // 4) Update `seen_mask[slot, picked] = 1.0` IN PLACE on device (gated by `slot_active`),
        //    and emit `firsts: [32] i32`.
        // SAFETY: `FirstGroups8 == Talked / 384 == 8`; every slice of a slot holds `picked_rank`.
        let picked_rank_dm: DmTensor<i32, Chip, m![1], FirstSlices, m![1 # 8]> =
            unsafe { picked_rank_all.reshape() };

        let picked_rank_vrf: VrfTensor<i32, Chip, m![1], FirstSlices, m![1 # 8]> = device
            .sub
            .begin(picked_rank_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let diff_dm: DmTensor<i32, Chip, m![1], FirstSlices, FirstPart> = device
            .main
            .begin(ranks_dm.view())
            .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
            .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, &picked_rank_vrf)
            .vector_final()
            .commit_trim::<m![Talked % 8]>()
            .commit();
        let slot_active_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, m![1 # 8]> = device
            .sub
            .begin(slot_active_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let seen_vrf: VrfTensor<f32, Chip, m![1], FirstSlices, FirstPart> = device
            .sub
            .begin(seen_dm.view())
            .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
            .to_vrf();
        let is_picked = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        let new_seen_dm: DmTensor<bf16, Chip, m![1], FirstSlices, FirstPart> = device
            .main
            .begin(diff_dm.view())
            .fetch::<m![Talked % 384 / 8], m![Talked % 8]>()
            .collect::<m![Talked % 384 / 8], m![Talked % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0i32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_reinterpret::<f32>()
            .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, Branched::rf(is_picked, &slot_active_vrf))
            .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &seen_vrf)
            .vector_final()
            .cast::<bf16, m![Talked % 8 # 16]>()
            .commit_trim::<m![Talked % 8]>()
            .commit();
        new_seen_dm
            .view()
            .to_hbm_view(&mut device.tdma, seen_mask.view_mut());

        // Emit `firsts = 3071 - picked_rank` from slice 0 of each slot (`32` slices -> `[32]`).
        let picked_rank_one: DmTensorView<
            '_,
            i32,
            Chip,
            m![1],
            m![TalkBatch32, Talked / 384 = 1 # 8],
            m![1 # 8],
        > = picked_rank_dm
            .view()
            .slice_tile::<m![Talked / 384], 1, m![TalkBatch32, Talked / 384 = 1 # 8]>(0);
        let firsts_dm: DmTensor<
            i32,
            Chip,
            m![1],
            m![TalkBatch32, Talked / 384 = 1 # 8],
            m![1 # 8],
        > = device
            .main
            .begin(picked_rank_one)
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp_with_mode(
                FxpBinaryOp::SubFxp,
                BinaryArgMode::Mode10,
                const { Talked::SIZE as i32 - 1 },
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: `Talked / 384 = 1 # 8` addresses the exact same 32 slices as `FirstRedOne`.
        let firsts_one: DmTensor<i32, Chip, m![1], FirstRedOne, m![1 # 8]> =
            unsafe { firsts_dm.reshape() };
        firsts_one.to_hbm(&mut device.tdma)
    }
}

/// 1-cluster (`m![1]`, 256-slice) biased affine projection `[R, In] -> [R, 1024]`:
/// `16` blocks of `64` x `16` parts of `In / 16`, `Broadcast1(8, 16)` (`InnerTime = 64`),
/// hoisted TRF weight + VRF bias across `R / 32` tiles.
#[derive(DeviceSend)]
pub struct SingleLinear1024Pe4<In: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![Half1024 / 64, In / ({ SixteenthOf<In> }), Half1024 % 64, In % ({ SixteenthOf<In> })],
    >,
    pub bias: HbmTensor<f32, Chip, m![Half1024]>,
}

impl<In: AxisName> SingleLinear1024Pe4<In> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        const { assert!(In::SIZE.is_multiple_of(256) && 64 * (In::SIZE / 16) <= 32768) };
        let part = In::SIZE / 16;
        let mut packed = Vec::with_capacity(Half1024::SIZE * In::SIZE);
        for b in 0..(Half1024::SIZE / 64) {
            for ch in 0..16 {
                for w in 0..64 {
                    let out = b * 64 + w;
                    for p in 0..part {
                        packed.push(bf16::from_f32(coeff(out, ch * part + p)));
                    }
                }
            }
        }
        let biases: Vec<f32> = (0..Half1024::SIZE).map(bias_fn).collect();
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        Half1024 / 64,
                        In / ({ SixteenthOf<In> }),
                        Half1024 % 64,
                        In % ({ SixteenthOf<In> })
                    ],
                >::from_vec(packed),
            )?,
            bias: HbmTensor::load(cx, HostTensor::<f32, m![Half1024]>::from_vec(biases))?,
        })
    }

    pub fn run<R: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![R, In]>,
    ) -> HbmTensor<bf16, Chip, m![R, Half1024]> {
        type Sl<In> = m![Half1024 / 512, Half1024 % 512 / 64, In / ({ SixteenthOf<In> })];
        type SrcSl<In> = m![Half1024 / 512, Tile32 % 8, In / ({ SixteenthOf<In> })];
        type Red = m![Half1024 / 64, 1 # 16];

        let w_dm: DmTensor<
            bf16,
            Chip,
            m![1],
            Sl<In>,
            m![Half1024 % 64, In % ({ SixteenthOf<In> })],
        > = self.weight.to_dm(&mut device.tdma);
        let w_trf: TrfTensor<
            bf16,
            Chip,
            m![1],
            Sl<In>,
            m![Half1024 % 8],
            m![Half1024 % 64 / 8, In % ({ SixteenthOf<In> }) / 16, In % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<
                m![Half1024 % 8, Half1024 % 64 / 8, In % ({ SixteenthOf<In> }) / 16],
                m![In % 16],
            >()
            .collect::<
                m![Half1024 % 8, Half1024 % 64 / 8, In % ({ SixteenthOf<In> }) / 16],
                m![In % 16 # 16],
            >()
            .to_trf();
        drop(w_dm);

        let b_dm: DmTensor<f32, Chip, m![1], Red, m![Half1024 % 64]> =
            self.bias.to_dm(&mut device.tdma);
        let b_vrf: VrfTensor<f32, Chip, m![1], Red, m![Half1024 % 64]> = device
            .sub
            .begin(b_dm.view())
            .fetch::<m![Half1024 % 64 / 8], m![Half1024 % 8]>()
            .collect::<m![Half1024 % 64 / 8], m![Half1024 % 8]>()
            .to_vrf();

        // SAFETY: `R == Tiles32<R> * Tile32`.
        let x_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles32<R> }, Tile32, In]> =
            unsafe { input.view().reshape() };
        let mut out_tiled: HbmTensor<bf16, Chip, m![{ Tiles32<R> }, Tile32, Half1024]> =
            HbmTensor::new();

        #[unroll]
        for tile in 0..RowTiles32Axis::<R>::SIZE {
            let x_src: DmTensor<
                bf16,
                Chip,
                m![1],
                SrcSl<In>,
                m![Tile32 / 8, In % ({ SixteenthOf<In> })],
            > = x_tiled
                .tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                    Tile32,
                    In
                ]>(tile)
                .to_dm(&mut device.tdma);
            let out_dm: DmTensor<
                bf16,
                Chip,
                m![1],
                Red,
                m![Tile32 / 8, Tile32 % 8, Half1024 % 64],
            > = device
                .main
                .begin(x_src.view())
                .fetch::<m![Tile32 / 8, In % ({ SixteenthOf<In> }) / 16], m![In % 16]>()
                .switch::<
                    Sl<In>,
                    m![Tile32 / 8, In % ({ SixteenthOf<In> }) / 16, Tile32 % 8],
                >(SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 16,
                })
                .collect::<
                    m![Tile32 / 8, In % ({ SixteenthOf<In> }) / 16, Tile32 % 8],
                    m![In % 16 # 16],
                >()
                .contract_outer::<
                    m![
                        Tile32 / 8,
                        In % ({ SixteenthOf<In> }) / 16,
                        Tile32 % 8,
                        Half1024 % 64 / 8
                    ],
                    m![In % 16 # 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Tile32 / 8, Tile32 % 8, Half1024 % 64 / 8]>()
                .contract_lane::<m![Tile32 / 8, Tile32 % 8, Half1024 % 64 / 8], m![Half1024 % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<Red, m![Tile32 / 8, Tile32 % 8, Half1024 % 64 / 8]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Tile32 / 8, Tile32 % 8, Half1024 % 64 / 4], m![Half1024 % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &b_vrf)
                .vector_widen_concat::<m![Tile32 / 8, Tile32 % 8, Half1024 % 64 / 8], m![Half1024 % 8]>()
                .vector_final()
                .cast::<bf16, m![Half1024 % 8 # 16]>()
                .commit_trim::<m![Half1024 % 8]>()
                .commit();
            out_dm.view().to_hbm_view(
                &mut device.tdma,
                out_tiled.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                    { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                    Tile32,
                    Half1024
                ]>(tile),
            );
        }

        // SAFETY: `Tiles32<R> * Tile32 == R`.
        unsafe { out_tiled.reshape() }
    }
}

/// 1-cluster (`m![1]`, 256-slice) single-launch `text_projection` (`fc1 -> SiLU -> fc2`,
/// `[R, 2048] -> [R, 2048]`) for 4-PE half-chip serving.
#[derive(DeviceSend)]
pub struct TextProjPe4 {
    pub fc1: [SingleLinear1024Pe4<TextWidth>; TwoHalves::SIZE],
    pub fc2: [SingleLinear1024Pe4<TextInner>; TwoHalves::SIZE],
}

impl<'a> Load<&'a Checkpoint> for TextProjPe4 {
    fn load(cx: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let (w1, b1) = cx.field("fc1", "text_projection.linear_fc1", |cx| {
            let w = cx.field("weight", "weight", |cx| {
                cx.floats(from, &[TextInner::SIZE, TextWidth::SIZE])
            })?;
            let b = cx.field("bias", "bias", |cx| cx.floats(from, &[TextInner::SIZE]))?;
            Ok::<_, LoadError>((w, b))
        })?;
        let (w2, b2) = cx.field("fc2", "text_projection.linear_fc2", |cx| {
            let w = cx.field("weight", "weight", |cx| {
                cx.floats(from, &[Text::SIZE, TextInner::SIZE])
            })?;
            let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Text::SIZE]))?;
            Ok::<_, LoadError>((w, b))
        })?;
        fn pack_pair<In: AxisName>(
            cx: &mut Context<'_>,
            w: &[f32],
            b: &[f32],
        ) -> Result<[SingleLinear1024Pe4<In>; TwoHalves::SIZE], LoadError> {
            let lo = SingleLinear1024Pe4::<In>::pack(
                cx,
                |out, inp| w[out * Text::SIZE + inp],
                |out| b[out],
            )?;
            let hi = SingleLinear1024Pe4::<In>::pack(
                cx,
                |out, inp| w[(Half1024::SIZE + out) * Text::SIZE + inp],
                |out| b[Half1024::SIZE + out],
            )?;
            Ok([lo, hi])
        }
        let fc1 = pack_pair::<TextWidth>(cx, &w1, &b1)?;
        let fc2 = pack_pair::<TextInner>(cx, &w2, &b2)?;
        Ok(Self { fc1, fc2 })
    }
}

impl<X> !Op<X> for TextProjPe4 {}

impl<'x, R: AxisName, E> Module<&'x HbmTensor<bf16, Chip, m![R, TextWidth]>, E, &mut ()>
    for TextProjPe4
{
    type Output = HbmTensor<bf16, Chip, m![R, Text]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![R, TextWidth]>,
    ) -> Self::Output {
        const { assert!(R::SIZE <= 128) };
        let h0 = self.fc1[0].run(device, input);
        let h1 = self.fc1[1].run(device, input);
        let mut mid_halves: HbmTensor<bf16, Chip, m![R, TwoHalves, Half1024]> = HbmTensor::new();
        h0.view().to_hbm_view(
            &mut device.tdma,
            mid_halves
                .view_mut()
                .tile::<m![TwoHalves], 1, m![R, TwoHalves = 1 #{!} 2, Half1024]>(0),
        );
        h1.view().to_hbm_view(
            &mut device.tdma,
            mid_halves
                .view_mut()
                .tile::<m![TwoHalves], 1, m![R, TwoHalves = 1 #{!} 2, Half1024]>(1),
        );
        // SAFETY: `TwoHalves * Half1024 == TextInner`.
        let mid: HbmTensor<bf16, Chip, m![R, TextInner]> = unsafe { mid_halves.reshape() };

        // Exact FP32 SiLU rounded once to BF16 across 256 slices (`m![TextInner / 8]`).
        let mid_dm: DmTensor<bf16, Chip, m![1], m![TextInner / 8], m![R, TextInner % 8]> =
            mid.to_dm(&mut device.tdma);
        let act_dm: DmTensor<bf16, Chip, m![1], m![TextInner / 8], m![R, TextInner % 8]> = device
            .main
            .begin(mid_dm.view())
            .fetch::<m![R], m![TextInner % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![R], m![TextInner % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R, TextInner % 8 / 4], m![TextInner % 4]>()
            .vector_silu()
            .vector_widen_concat::<m![R], m![TextInner % 8]>()
            .vector_final()
            .cast::<bf16, m![TextInner % 8 # 16]>()
            .commit_trim::<m![TextInner % 8]>()
            .commit();
        let act: HbmTensor<bf16, Chip, m![R, TextInner]> = act_dm.to_hbm(&mut device.tdma);

        let o0 = self.fc2[0].run(device, &act);
        let o1 = self.fc2[1].run(device, &act);
        let mut out_halves: HbmTensor<bf16, Chip, m![R, TwoHalves, Half1024]> = HbmTensor::new();
        o0.view().to_hbm_view(
            &mut device.tdma,
            out_halves
                .view_mut()
                .tile::<m![TwoHalves], 1, m![R, TwoHalves = 1 #{!} 2, Half1024]>(0),
        );
        o1.view().to_hbm_view(
            &mut device.tdma,
            out_halves
                .view_mut()
                .tile::<m![TwoHalves], 1, m![R, TwoHalves = 1 #{!} 2, Half1024]>(1),
        );
        // SAFETY: `TwoHalves * Half1024 == Text`.
        unsafe { out_halves.reshape() }
    }
}
