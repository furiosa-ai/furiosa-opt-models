//! `x * scale + shift` per feature over HBM rows, the FP32 scale and shift device vectors: the
//! last step of a norm whose statistics span rows, as a group norm's do.
//!
//! - It moves rows in the tiles of [`super::layer_norm`] and keeps both vectors in its registers.

use super::{Tile, TilePart, TileRows};
use crate::Op;
use furiosa_opt_std::prelude::*;

/// Every row's features scaled and shifted by the features' own FP32 factors.
pub struct ChannelAffine<'a, W: AxisName, Chips: M> {
    /// Factor per feature.
    pub scale: &'a HbmTensor<f32, Chips, m![W]>,
    /// Offset per feature, added after the factor.
    pub shift: &'a HbmTensor<f32, Chips, m![W]>,
}

/// The scale and the shift.
const VECTORS: usize = 2;

/// Rows of `D` as `bf16(x * scale + shift)`, FP32 inside.
impl<D, W: AxisName, R: AxisName, Chips: M> Op<&HbmTensor<D, Chips, m![R, W]>>
    for ChannelAffine<'_, W, Chips>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, m![R, W]>) -> Self::Output {
        type T<W> = Symbol<TileRows<W, VECTORS>>;
        let tiles = const {
            assert!(
                R::SIZE.is_multiple_of(TileRows::<W, VECTORS>::SIZE),
                "rows come in whole tiles"
            );
            R::SIZE / TileRows::<W, VECTORS>::SIZE
        };
        let feature = |device: &mut Device, vector: &HbmTensor<f32, Chips, m![W]>| {
            let in_dm: Tile<f32, R, W, VECTORS, Chips> = vector.view().to_dm(&mut device.tdma);
            device
                .sub
                .begin(in_dm.view())
                .fetch::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                .to_vrf::<TilePart<W, VECTORS>>()
        };
        let (scale, shift) = (feature(device, self.scale), feature(device, self.shift));
        let to_dm = |device: &mut Device, at: usize, tile: &mut Tile<D, R, W, VECTORS, Chips>| {
            input
                .view()
                .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 # (R / ({ T<W> })), R % ({ T<W> }), W]>(at)
                .to_dm_view(&mut device.tdma, tile.view_mut());
        };
        let mut output = HbmTensor::new();
        let mut store = |device: &mut Device,
                         tile: &Tile<bf16, R, W, VECTORS, Chips>,
                         at: usize| {
            tile.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 #{!} (R / ({ T<W> })), R % ({ T<W> }), W]>(at),
            );
        };
        let apply = |device: &mut Device,
                     rows: &Tile<D, R, W, VECTORS, Chips>,
                     applied: &mut Tile<bf16, R, W, VECTORS, Chips>| {
            device
                .main
                .begin(rows.view())
                .fetch::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ TilePart<W, VECTORS> } / 8, W % 8 / 4 % 2], m![W % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
                .vector_widen_concat::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, &shift)
                .vector_final()
                .cast::<bf16, m![W % 8 # 16]>()
                .commit_trim::<m![W % 8]>()
                .commit_view(applied.view_mut());
        };
        let (mut first, mut second): (
            Tile<D, R, W, VECTORS, Chips>,
            Tile<D, R, W, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut kept, mut held): (
            Tile<bf16, R, W, VECTORS, Chips>,
            Tile<bf16, R, W, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        to_dm(&mut *device, 0, &mut first);
        if const { R::SIZE / TileRows::<W, VECTORS>::SIZE > 1 } {
            to_dm(&mut *device, 1, &mut second);
        }
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            apply(&mut *device, &first, &mut kept);
            to_dm(&mut *device, (at + 2).min(tiles - 1), &mut first);
            store(&mut *device, &kept, at);
            apply(&mut *device, &second, &mut held);
            to_dm(&mut *device, (at + 3).min(tiles - 1), &mut second);
            store(&mut *device, &held, at + 1);
        }
        if const { R::SIZE / TileRows::<W, VECTORS>::SIZE % 2 == 1 } {
            apply(&mut *device, &first, &mut kept);
            store(&mut *device, &kept, tiles - 1);
        }
        output
    }
}
