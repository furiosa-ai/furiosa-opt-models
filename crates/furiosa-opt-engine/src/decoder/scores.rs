//! The vocabulary scores of hidden rows: launches of a causal model's head over the rows a launch
//! of its base model returned.

use super::{HbmTensor, Rows};
use crate::forward;
use furiosa_opt_models::ops::index::gather;
use furiosa_opt_models::ops::linear::Affine;
use furiosa_opt_models::tensor::axis::Rows as Envelope;
use furiosa_opt_models::tensor::memory::{Dtype, alias};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use std::io;

/// Rows one launch of the head projects: the most lanes the head stages in one pass.
type Tile = Envelope<32>;

/// The refusal of scores by a decoder whose launches write none.
pub(super) fn unserved() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "the decoder returns no vocabulary scores",
    )
}

/// Each row's FP32 scores of the padded vocabulary `V` under `head`, `[rows, V]`, returned once the
/// device accepted the launches, a tile of the `hidden` rows each.
pub(super) async fn of<H: AxisName, V: AxisName>(
    head: &Affine<
        furiosa_opt_std::prelude::HbmTensor<bf16, Chip, m![V, H]>,
        furiosa_opt_std::prelude::HbmTensor<f32, Chip, m![V]>,
    >,
    device: &mut Device,
    hidden: &Rows<bf16, m![H]>,
) -> io::Result<HbmTensor> {
    let count = hidden.len();
    let (row, width) = (Rows::<bf16, m![H]>::bytes(), Rows::<f32, m![V]>::bytes());
    // A launch writes whole tiles, so the last one's spare rows need storage too.
    let tiles = count.div_ceil(Tile::SIZE);
    let scores =
        HbmBuffer::alloc(device, tiles.max(1) * Tile::SIZE * width).map_err(io::Error::other)?;
    for tile in 0..tiles {
        let start = tile * Tile::SIZE;
        let live = start..count.min(start + Tile::SIZE);
        let rows = live
            .map(|at| alias(hidden.buffer(), at * row..(at + 1) * row))
            .collect::<io::Result<Vec<_>>>()?;
        let rows: gather::RowStorage<H, bf16> = rows.into();
        let mut input = gather::Rows::<'_, bf16, H, Tile>::new(&mut *device, &rows).await?;
        let mut place: furiosa_opt_std::prelude::HbmTensor<f32, Chip, m![Tile, V]> =
            alias(&scores, start * width..(start + Tile::SIZE) * width)?;
        let head = Affine::new(&head.weight, &head.bias);
        launch(forward, (&mut *device, &head, (), &mut (), &mut input))
            .output(&mut place)
            .submit()
            .accepted()
            .map(drop)
            .map_err(io::Error::other)?;
    }
    Ok(HbmTensor {
        buffer: scores.alias(..count * width).map_err(io::Error::other)?,
        shape: vec![count, V::SIZE],
        dtype: Dtype::F32,
    })
}
