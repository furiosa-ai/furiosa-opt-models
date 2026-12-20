//! Wan's frame, height and width rotary coefficients and attention masks.

use super::attention::{Joined, PromptPack, PromptRows, Spans, Video};
use super::stages::PatchGrid;
use super::{Chips, Head};
use crate::ops::attention::{flash, full::PackPlan};
use crate::ops::rotary::Rotation;
use furiosa_opt_std::prelude::*;
use std::io;

const ROTARY_BASE: f64 = 10_000.0;

impl<R: AxisName> Video<R> {
    /// Upload geometry for a patch grid in frame, height and width order. Unused rows at the end
    /// of the final chip take identity rotations and are excluded from attention keys.
    pub async fn upload(device: &mut Device, patches: &PatchGrid<R>) -> io::Result<Self> {
        let grid = patches.grid();
        let [frames, height, width] = grid;
        let keys = frames * height * width;
        if keys < flash::MULTI_SPAN_MIN_KEYS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Wan video attention requires at least three key spans",
            ));
        }
        let plan = PackPlan::try_from_runs(0..Joined::<R>::SIZE, [(0..keys, 0..keys)])?;
        let spatial = 2 * (Head::SIZE / 6);
        let parts = [Head::SIZE - 2 * spatial, spatial, spatial];
        let half = Head::SIZE / 2;
        let mut low = vec![bf16::from_f32(0.); Joined::<R>::SIZE * Head::SIZE];
        let mut high = low.clone();
        for row in 0..Joined::<R>::SIZE {
            let position = [row / (height * width), row / width % height, row % width];
            let start = row * Head::SIZE;
            let mut coordinate = 0;
            for (axis, dimensions) in parts.into_iter().enumerate() {
                for pair in 0..dimensions / 2 {
                    let phase = if row < keys {
                        position[axis] as f64
                            * ROTARY_BASE.powf(-(2. * pair as f64) / dimensions as f64)
                    } else {
                        0.0
                    };
                    let (sine, cosine) = phase.sin_cos();
                    let at = start + coordinate;
                    low[at] = bf16::from_f32(cosine as f32);
                    low[at + half] = bf16::from_f32(sine as f32);
                    high[at] = bf16::from_f32(-sine as f32);
                    high[at + half] = bf16::from_f32(cosine as f32);
                    coordinate += 1;
                }
            }
        }
        let low = HostTensor::<bf16, m![{ Chips }, R, Head]>::from_vec(low)
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let high = HostTensor::<bf16, m![{ Chips }, R, Head]>::from_vec(high)
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let visible = visibility::<Spans<R>>(device, keys).await?;
        let pack = crate::ops::attention::full::PackInputs::upload(device, &plan).await?;
        Ok(Self {
            rotation: Rotation { low, high },
            visible,
            pack,
        })
    }
}

/// Prepare the one cross-attention span. Diffusers feeds all 512 prompt rows to the transformer.
pub async fn prompt(device: &mut Device) -> io::Result<PromptPack> {
    let keys = Joined::<PromptRows>::SIZE;
    let plan = PackPlan::try_from_runs(0..keys, [(0..keys, 0..keys)])?;
    PromptPack::upload(device, &plan).await
}

async fn visibility<S: AxisName>(
    device: &mut Device,
    keys: usize,
) -> io::Result<flash::Visible<S, Chips>> {
    let capacity = S::SIZE * flash::Span::SIZE;
    let host = HostTensor::<bf16, m![S, { Symbol<flash::Span> }]>::from_vec(
        (0..capacity).map(|row| bf16::from_f32(u8::from(row < keys) as f32)),
    );
    host.to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}
