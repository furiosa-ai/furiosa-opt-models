//! Engine-owned joint request with model-checked numerical metadata.

use crate::Error;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    Rotation, RowInputs, joint, packing::Packing,
};
use furiosa_opt_std::prelude::*;

pub(super) use furiosa_opt_kernels::models::diffusion::minimax_h3::request::{Inputs, Prepared};

/// Host geometry stays outside device arguments; numerical entries borrow only `inputs`.
pub(super) struct Request<R: AxisName, K: AxisName, T, A, V> {
    pub(super) packing: Packing,
    pub(super) inputs: Inputs<R, K, T, A, V>,
    pub(super) joint: joint::Request,
}

impl<R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName> Request<R, K, T, A, V> {
    /// Upload one checked metadata set before the engine admits any numerical reader.
    pub(super) async fn upload(
        prepared: Prepared<R, K, T, A, V>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        let packing = prepared.packing();
        let blocks = prepared.blocks().upload(device).await?;
        let rows = RowInputs::upload(device, prepared.rows()).await?;
        let joint = prepared.upload_joint(device).await?;
        let ([low, high], visible) = prepared.into_coefficients();
        let low = low
            .to_hbm(&mut device.pdma)
            .await
            .map_err(Error::device("pipeline"))?;
        let high = high
            .to_hbm(&mut device.pdma)
            .await
            .map_err(Error::device("pipeline"))?;
        let visible = visible
            .to_hbm(&mut device.pdma)
            .await
            .map_err(Error::device("pipeline"))?;
        let inputs = Inputs::new(blocks, rows, Rotation { low, high }, visible);
        Ok(Self {
            packing,
            inputs,
            joint,
        })
    }
}
