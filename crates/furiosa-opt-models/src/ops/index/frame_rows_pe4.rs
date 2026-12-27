//! 1-cluster (`m![1]`, 256-slice) multi-codebook row gather + FP32 sum + residual add ops.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::ops::pointwise::add_pe4::add_bf16_pe4;
use crate::tensor::axis::Sixteen;
use crate::tensor::cache::Block;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

axes![TwoHalves = 2, EightGroups = 8, Lanes256 = 256];

type Dm1<D, S, E> = DmTensor<D, Chip, m![1], S, E>;
type Vrf1<D, S, E> = VrfTensor<D, Chip, m![1], S, E>;
type Hbm1<D, E> = HbmTensor<D, Chip, E>;

/// Number of 256-row gather chunks in `16 * R` picks (`R / 16` for `R in {16, 32, 64, 128}`).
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

/// Codebook groups gathered per 256-slice chunk (`256 / R`: `16`, `8`, `4`, or `2`).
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

/// 1-cluster (`m![1]`, 256-slice) single-launch gather + FP32 sum of 16 codebook rows (rounded
/// once to BF16) + residual add. Requires `R <= 128` and `W == 2048`.
#[derive(DeviceSend)]
pub struct FrameRowsPe4<'a, R: AxisName, Picks: AxisName, Table: AxisName, W: AxisName> {
    pub codecs: &'a HbmTensor<bf16, Chip, m![Table, W]>,
    pub marker: PhantomData<(R, Picks)>,
}

impl<X, R: AxisName, Picks: AxisName, Table: AxisName, W: AxisName> !Op<X>
    for FrameRowsPe4<'_, R, Picks, Table, W>
{
}

impl<'x, R: AxisName, Picks: AxisName, Table: AxisName, W: AxisName, E>
    Module<
        (
            &'x HbmTensor<i32, Chip, m![Picks]>,
            &'x HbmTensor<bf16, Chip, m![R, W]>,
        ),
        E,
        &mut (),
    > for FrameRowsPe4<'_, R, Picks, Table, W>
{
    type Output = HbmTensor<bf16, Chip, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (offsets, texts): (
            &'x HbmTensor<i32, Chip, m![Picks]>,
            &'x HbmTensor<bf16, Chip, m![R, W]>,
        ),
    ) -> Self::Output {
        const { assert!(Picks::SIZE == Sixteen::SIZE * R::SIZE && R::SIZE <= 128) };
        // SAFETY: `Picks == GatherChunks<R> * Lanes256`.
        let offsets_chunked: HbmTensorView<'_, i32, Chip, m![{ GatherChunks<R> }, Lanes256]> =
            unsafe { offsets.view().reshape() };
        frame_rows_pe4_with_chunks::<R, Table, W>(device, self.codecs, texts, |device, chunk| {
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
}

/// 1-cluster (`m![1]`, 256-slice) zero-host-sync codebook gather + FP32 sum + residual add
/// directly from contiguous device-resident `codes: [16, Batch]`.
#[derive(DeviceSend)]
pub struct FrameRowsPe4FromCodes<'a, Table: AxisName, W: AxisName> {
    pub codecs: &'a HbmTensor<bf16, Chip, m![Table, W]>,
    pub group_bases: &'a HbmTensor<i32, Chip, m![Sixteen, 1 # 8]>,
    pub group_max: &'a HbmTensor<i32, Chip, m![Sixteen, 1 # 8]>,
}

impl<X, Table: AxisName, W: AxisName> !Op<X> for FrameRowsPe4FromCodes<'_, Table, W> {}

impl<'x, Table: AxisName, W: AxisName, Batch: AxisName, E>
    Module<
        (
            &'x HbmTensor<i32, Chip, m![Sixteen, Batch]>,
            &'x HbmTensor<bf16, Chip, m![Batch, W]>,
        ),
        E,
        &mut (),
    > for FrameRowsPe4FromCodes<'_, Table, W>
{
    type Output = HbmTensor<bf16, Chip, m![Batch, W]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (codes, texts): (
            &'x HbmTensor<i32, Chip, m![Sixteen, Batch]>,
            &'x HbmTensor<bf16, Chip, m![Batch, W]>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Sixteen::SIZE == TwoHalves::SIZE * EightGroups::SIZE && W::SIZE * 2 == (1 << 12)
            )
        };
        // SAFETY: `Sixteen == TwoHalves * EightGroups` (`16 == 2 * 8`).
        let codes_chunks: HbmTensorView<'_, i32, Chip, m![TwoHalves, EightGroups, Batch]> =
            unsafe { codes.view().reshape() };
        let bases_chunks: HbmTensorView<'_, i32, Chip, m![TwoHalves, EightGroups, 1 # 8]> =
            unsafe { self.group_bases.view().reshape() };
        let max_chunks: HbmTensorView<'_, i32, Chip, m![TwoHalves, EightGroups, 1 # 8]> =
            unsafe { self.group_max.view().reshape() };

        frame_rows_pe4_with_chunks::<Batch, Table, W>(
            device,
            self.codecs,
            texts,
            |device, chunk| {
                // SAFETY: tiling outermost `TwoHalves` to 1 leaves contiguous `[EightGroups, ...]`.
                let c_view: HbmTensorView<'_, i32, Chip, m![EightGroups, Batch]> = unsafe {
                    codes_chunks
                        .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, EightGroups, Batch]>(chunk)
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
                let codes_dm = c_view.to_dm(&mut device.tdma);
                let bases_dm = b_view.to_dm(&mut device.tdma);
                let max_dm = m_view.to_dm(&mut device.tdma);
                codes_to_gather_offsets_pe4::<EightGroups, Batch>(
                    device, codes_dm, bases_dm, max_dm,
                )
            },
        )
    }
}

/// 16-slot (`active_waves <= 2`) fast path of [`FrameRowsPe4FromCodes`]: gathers only slots `0..16`
/// in one 256-row chunk (`16 * 16 = 256`) and writes `[16, W]` directly into staging.
#[derive(DeviceSend)]
pub struct FrameRowsPe4FromCodes16<'a, Table: AxisName, W: AxisName> {
    pub codecs: &'a HbmTensor<bf16, Chip, m![Table, W]>,
    pub group_bases: &'a HbmTensor<i32, Chip, m![Sixteen, 1 # 8]>,
    pub group_max: &'a HbmTensor<i32, Chip, m![Sixteen, 1 # 8]>,
}

impl<X, Table: AxisName, W: AxisName> !Op<X> for FrameRowsPe4FromCodes16<'_, Table, W> {}

impl<'x, Table: AxisName, W: AxisName, Batch: AxisName, E>
    Module<
        (
            &'x HbmTensor<i32, Chip, m![Sixteen, Batch]>,
            &'x HbmTensor<bf16, Chip, m![Block, W]>,
        ),
        E,
        &mut (),
    > for FrameRowsPe4FromCodes16<'_, Table, W>
{
    type Output = HbmTensor<bf16, Chip, m![Block, W]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (codes, texts): (
            &'x HbmTensor<i32, Chip, m![Sixteen, Batch]>,
            &'x HbmTensor<bf16, Chip, m![Block, W]>,
        ),
    ) -> Self::Output {
        const { assert!(Batch::SIZE == TwoHalves::SIZE * Block::SIZE && W::SIZE * 2 == (1 << 12)) };
        frame_rows_pe4_with_chunks::<Block, Table, W>(
            device,
            self.codecs,
            texts,
            |device, _chunk| {
                // SAFETY: `Batch == TwoHalves * Block` (`32 == 2 * 16`).
                let codes_2x16: HbmTensorView<'_, i32, Chip, m![Sixteen, TwoHalves, Block]> =
                    unsafe { codes.view().reshape() };
                let codes_16 =
                    codes_2x16.tile::<m![TwoHalves], 1, m![Sixteen, TwoHalves = 1 # 2, Block]>(0);
                let codes_dm = codes_16.to_dm(&mut device.tdma);
                let bases_dm = self.group_bases.to_dm(&mut device.tdma);
                let max_dm = self.group_max.to_dm(&mut device.tdma);
                codes_to_gather_offsets_pe4::<Sixteen, Block>(device, codes_dm, bases_dm, max_dm)
            },
        )
    }
}

fn frame_rows_pe4_with_chunks<R: AxisName, Table: AxisName, W: AxisName>(
    device: &mut Device,
    codecs: &Hbm1<bf16, m![Table, W]>,
    texts: &Hbm1<bf16, m![R, W]>,
    mut chunk_idx: impl FnMut(&mut Device, usize) -> Hbm1<i32, m![Lanes256]>,
) -> Hbm1<bf16, m![R, W]> {
    const { assert!(R::SIZE <= 128 && W::SIZE == 2048) };
    let mut acc: Dm1<f32, m![W / 8], m![R, W % 8]> = DmTensor::new();
    #[unroll]
    for chunk in 0..GatherChunksAxis::<R>::SIZE {
        let idx = chunk_idx(device, chunk);
        let sel_1d: Dm1<bf16, m![Lanes256], m![W]> = codecs
            .gather::<m![Table], m![W]>()
            .by_byte_offsets(&idx)
            .to_dm(&mut device.tdma);
        // SAFETY: `Lanes256 == GroupsPerChunk<R> * R`.
        let selected: Dm1<bf16, m![{ GroupsPerChunk<R> }, R], m![W]> = unsafe { sel_1d.reshape() };
        let g_all_dm: Dm1<bf16, m![W / 8], m![{ GroupsPerChunk<R> }, R, W % 8]> =
            selected.to_dm(&mut device.tdma);
        drop(selected);
        #[unroll]
        for lg in 0..GroupsPerChunkAxis::<R>::SIZE {
            let group = chunk * GroupsPerChunkAxis::<R>::SIZE + lg;
            // SAFETY: tiling outermost `GroupsPerChunk<R>` to 1 leaves contiguous `[R, W % 8]`.
            let g_view: DmTensorView<'_, bf16, Chip, m![1], m![W / 8], m![R, W % 8]> = unsafe {
                g_all_dm
                    .view()
                    .tile::<m![{ GroupsPerChunk<R> }], 1, m![
                        { GroupsPerChunk<R> } = 1 # ({ GroupsPerChunk<R> }),
                        R,
                        W % 8
                    ]>(lg)
                    .reshape()
            };
            acc = if group == 0 {
                device
                    .main
                    .begin(g_view)
                    .fetch::<m![R], m![W % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![R], m![W % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![W % 8]>()
                    .commit()
            } else {
                let prev_vrf: Vrf1<f32, m![W / 8], m![R, W % 8]> = device
                    .sub
                    .begin(acc.view())
                    .fetch::<m![R], m![W % 8]>()
                    .collect::<m![R], m![W % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(g_view)
                    .fetch::<m![R], m![W % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![R], m![W % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![R, W % 8 / 4], m![W % 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, &prev_vrf)
                    .vector_widen_concat::<m![R], m![W % 8]>()
                    .vector_final()
                    .commit_trim::<m![W % 8]>()
                    .commit()
            };
        }
    }
    let sum_dm: Dm1<bf16, m![W / 8], m![R, W % 8]> = device
        .main
        .begin(acc.view())
        .fetch::<m![R], m![W % 8]>()
        .collect::<m![R], m![W % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![W % 8 # 16]>()
        .commit_trim::<m![W % 8]>()
        .commit();
    let text_dm = texts.to_dm(&mut device.tdma);
    add_bf16_pe4::<R, W>(device, &sum_dm, &text_dm).to_hbm(&mut device.tdma)
}

fn codes_to_gather_offsets_pe4<G: AxisName, R: AxisName>(
    device: &mut Device,
    codes_dm: Dm1<i32, m![[G, R / 8] # 256], m![R % 8]>,
    bases_dm: Dm1<i32, m![[G, R / 8] # 256], m![1 # 8]>,
    max_dm: Dm1<i32, m![[G, R / 8] # 256], m![1 # 8]>,
) -> Hbm1<i32, m![Lanes256]> {
    const { assert!(G::SIZE * R::SIZE == Lanes256::SIZE) };
    type Sl<G, R> = m![[G, R / 8] # 256];
    let max_vrf: Vrf1<i32, Sl<G, R>, m![1 # 8]> = device
        .sub
        .begin(max_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let bases_vrf: Vrf1<i32, Sl<G, R>, m![1 # 8]> = device
        .sub
        .begin(bases_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let clamped_dm: Dm1<i32, Sl<G, R>, m![R % 8]> = device
        .main
        .begin(codes_dm.view())
        .fetch::<m![1], m![R % 8]>()
        .collect::<m![1], m![R % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpI32::Min, &max_vrf)
        .vector_clip(ClipBinaryOpI32::Max, 0i32)
        .vector_final()
        .commit_trim::<m![R % 8]>()
        .commit();
    let offsets_dm: Dm1<i32, Sl<G, R>, m![R % 8]> = device
        .main
        .begin(clamped_dm.view())
        .fetch::<m![1], m![R % 8]>()
        .collect::<m![1], m![R % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &bases_vrf)
        .vector_fxp(FxpBinaryOp::LeftShift, 12)
        .vector_final()
        .commit_trim::<m![R % 8]>()
        .commit();
    let offsets_2d: Hbm1<i32, m![G, R]> = offsets_dm.to_hbm(&mut device.tdma);
    // SAFETY: `G * R == 256 == Lanes256`.
    unsafe { offsets_2d.reshape() }
}

#[cfg(test)]
#[allow(clippy::arbitrary_source_item_ordering)]
mod tests {
    use super::{GatherChunksAxis, GroupsPerChunkAxis, Lanes256};
    use furiosa_opt_std::prelude::*;

    axes![R16 = 16, R32 = 32, R64 = 64, R128 = 128];

    #[test]
    fn frame_rows_pe4_chunk_and_group_geometry() {
        assert_eq!(GatherChunksAxis::<R16>::SIZE, 1);
        assert_eq!(GroupsPerChunkAxis::<R16>::SIZE, 16);
        assert_eq!(GatherChunksAxis::<R32>::SIZE, 2);
        assert_eq!(GroupsPerChunkAxis::<R32>::SIZE, 8);
        assert_eq!(GatherChunksAxis::<R64>::SIZE, 4);
        assert_eq!(GroupsPerChunkAxis::<R64>::SIZE, 4);
        assert_eq!(GatherChunksAxis::<R128>::SIZE, 8);
        assert_eq!(GroupsPerChunkAxis::<R128>::SIZE, 2);
        for (chunks, groups, rows) in [(1, 16, 16), (2, 8, 32), (4, 4, 64), (8, 2, 128)] {
            assert_eq!(chunks * groups, 16);
            assert_eq!(groups * rows, Lanes256::SIZE);
        }
    }
}
