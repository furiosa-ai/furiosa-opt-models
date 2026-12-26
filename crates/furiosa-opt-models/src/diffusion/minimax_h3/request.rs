//! Engine-owned joint request with model-checked numerical metadata.

use furiosa_opt_kernels::models::diffusion::minimax_h3::{joint_v2, packing::Plan};
use furiosa_opt_kernels::ops::{index::packed::RowInputs, rotary::Rotation};
use furiosa_opt_std::prelude::*;
use std::io;

pub(super) use furiosa_opt_kernels::models::diffusion::minimax_h3::request::{Inputs, Prepared};

/// Host geometry stays outside device arguments; numerical entries borrow only `inputs`.
pub(super) struct Request<R: AxisName, K: AxisName, T, A, V> {
    pub(super) plan: Plan,
    pub(super) inputs: Inputs<R, K, T, A, V>,
    pub(super) joint: joint_v2::Request,
}

impl<R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName> Request<R, K, T, A, V> {
    /// Upload one checked metadata set before the engine admits any numerical reader.
    pub(super) async fn upload(
        prepared: Prepared<R, K, T, A, V>,
        device: &mut Device,
    ) -> io::Result<Self> {
        let plan = prepared.plan();
        let blocks = prepared.blocks().upload(device).await?;
        let rows = RowInputs::upload(device, prepared.rows()).await?;
        let joint = prepared.upload_joint(device).await?;
        let ([low, high], visible) = prepared.into_coefficients();
        let low = low
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let high = high
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let visible = visible
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let inputs = Inputs::new(blocks, rows, Rotation { low, high }, visible);
        Ok(Self {
            plan,
            inputs,
            joint,
        })
    }
}
