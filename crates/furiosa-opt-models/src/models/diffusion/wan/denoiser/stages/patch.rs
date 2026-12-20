//! The input patch projection uses the velocity head's patch order throughout sampling.

use super::super::attention::Rows;
use super::super::{CHANNELS, Chips, Hidden, PATCH, ROTARY_LENGTH};
use super::{PatchValues, load_projection};
use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::Biased;
use crate::ops::pointwise::cast::convert;
use furiosa_opt_std::prelude::*;
use std::{io, marker::PhantomData};

type PackedNoise<R> = HostTensor<f32, m![{ Chips }, R, PatchValues]>;

/// One FP32 latent row per patch. The fastest axis is the latent channel.
pub type PatchRows<R> = HbmTensor<f32, Chips, m![R, PatchValues]>;

/// Convert the convolution's columns once at load so scheduler output goes
/// straight into the next prediction, with no per-step patch reordering.
#[derive(DeviceSend, Load)]
#[load(tree)]
pub struct PatchProjection(Biased<PatchValues, Hidden, Chips>);

impl Load<&Checkpoint> for PatchProjection {
    fn load(context: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        load_projection(context, source, Hidden::SIZE, |cx| {
            let [pt, ph, pw] = PATCH;
            let weight = cx.floats(source, &[Hidden::SIZE, CHANNELS, pt, ph, pw])?;
            let positions = pt * ph * pw;
            let reordered = weight.chunks_exact(PatchValues::SIZE).flat_map(|row| {
                (0..PatchValues::SIZE)
                    .map(move |at| bf16::from_f32(row[at % CHANNELS * positions + at / CHANNELS]))
            });
            let host = HostTensor::<bf16, m![Hidden, PatchValues]>::from_vec(reordered);
            HbmTensor::load(cx, host)
        })
        .map(Self)
    }
}

impl<R: AxisName> Op<&PatchRows<R>> for PatchProjection {
    type Output = Rows<R>;

    fn forward(&self, device: &mut Device, input: &PatchRows<R>) -> Self::Output {
        // Two adjacent rows make a full 256-byte BF16 transfer.
        const { assert!(R::SIZE.is_multiple_of(128)) };
        type Tile<R> =
            DmTensor<f32, Chips, m![R % 128 / 64], m![R % 64 / 2 # 256], m![R % 2, PatchValues]>;
        let mut packed = HbmTensor::<bf16, Chips, m![R, PatchValues]>::new();
        for at in 0..R::SIZE / 128 {
            let values: Tile<R> = input
                .view()
                .tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), R % 128, PatchValues]>(at)
                .to_dm(&mut device.tdma);
            convert::<_, bf16, _, _, _, _>(device, values)
                .view()
                .to_hbm_view(
                    &mut device.tdma,
                    packed.view_mut().tile::<m![R / 128], 1, m![
                        R / 128 = 1 #{!} (R / 128), R % 128, PatchValues
                    ]>(at),
                );
        }
        self.0.forward(device, &packed)
    }
}

/// Geometry of one latent in frame, height, width order. The first chips
/// contain complete rows. The unused suffix is excluded from attention.
pub struct PatchGrid<R> {
    grid: [usize; 3],
    rows: PhantomData<R>,
}

impl<R: AxisName> PatchGrid<R> {
    /// Check the latent dimensions before allocating the input.
    pub fn new(latent: [usize; 3]) -> io::Result<Self> {
        if latent
            .into_iter()
            .zip(PATCH)
            .any(|(size, patch)| !size.is_multiple_of(patch))
        {
            return Err(invalid(
                "Wan latent dimensions must divide into whole patches",
            ));
        }
        let grid = std::array::from_fn(|axis| latent[axis] / PATCH[axis]);
        if grid
            .into_iter()
            .any(|extent| !(1..=ROTARY_LENGTH).contains(&extent))
            || grid.iter().product::<usize>() > Chips::SIZE * R::SIZE
            || R::SIZE == 0
            || !R::SIZE.is_multiple_of(128)
        {
            return Err(invalid(
                "Wan patch grid does not fit the compiled row layout",
            ));
        }
        Ok(Self {
            grid,
            rows: PhantomData,
        })
    }

    /// Grid for `Video::upload`.
    pub(in crate::models::diffusion::wan) fn grid(&self) -> [usize; 3] {
        self.grid
    }

    /// Visit each live patch element and the corresponding [channel, frame, y, x] coordinate.
    fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        let [frames, height, width] = self.grid;
        let [pt, ph, pw] = PATCH;
        (0..frames * height * width * PatchValues::SIZE).map(move |at| {
            let patch = at / PatchValues::SIZE;
            let inner = at % PatchValues::SIZE / CHANNELS;
            let channel = at % CHANNELS;
            let frame = patch / (height * width) * pt + inner / (ph * pw);
            let y = patch / width % height * ph + inner / pw % ph;
            let x = patch % width * pw + inner % pw;
            ((channel * frames * pt + frame) * height * ph + y) * width * pw + x
        })
    }

    /// Pack initial noise once, in the same order as the final velocity.
    pub fn pack(&self, latent: &[f32]) -> io::Result<PackedNoise<R>> {
        if latent.len() != self.grid.iter().product::<usize>() * PatchValues::SIZE {
            return Err(invalid("Wan latent length does not match the patch grid"));
        }
        let mut rows = vec![0.; Chips::SIZE * R::SIZE * PatchValues::SIZE];
        for (slot, index) in rows.iter_mut().zip(self.indices()) {
            *slot = latent[index];
        }
        Ok(HostTensor::from_vec(rows))
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::axis::Rows;

    #[test]
    fn packs_video_in_patch_then_pixel_then_channel_order() {
        let grid = PatchGrid::<Rows<128>>::new([3, 16, 34]).unwrap();
        let mut latent = vec![0.; 16 * 3 * 16 * 34];
        let mut expected = Vec::new();
        for frame in 0..3 {
            for y in (0..16).step_by(2) {
                for x in (0..34).step_by(2) {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            for channel in 0..16 {
                                let value = (expected.len() + 1) as f32;
                                latent[((channel * 3 + frame) * 16 + y + dy) * 34 + x + dx] = value;
                                expected.push(value);
                            }
                        }
                    }
                }
            }
        }
        let rows = grid.pack(&latent).unwrap().into_vec();
        assert_eq!(&rows[..expected.len()], expected);
        assert!(rows[expected.len()..].iter().all(|&v| v == 0.));
    }

    #[test]
    fn refuses_incomplete_patches_and_wrong_input_lengths() {
        type Grid = PatchGrid<Rows<128>>;
        let error = Grid::new([1, 60, 103]).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("whole patches"));
        let error = Grid::new([1, 60, 104]).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("does not fit"));
        let grid = Grid::new([1, 2, 2]).unwrap();
        let error = grid.pack(&[0.; 63]).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("latent length"));
    }
}
