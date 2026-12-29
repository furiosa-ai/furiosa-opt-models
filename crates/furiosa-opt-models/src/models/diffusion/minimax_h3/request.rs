//! One prompt's conditioned text and checked metadata, shared by its denoising steps.

use super::{AudioRows, JointRows, KeySpans, TextRows, VideoRows, occupied};
use crate::Error;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    Rotation, RowInputs,
    embeddings::{Chips, Width},
    packing::{PARTS, Packing},
    request::{self, KEY_RUNS},
};
use furiosa_opt_kernels::ops::{attention::flash, collective::Pieces};
use furiosa_opt_kernels::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;

/// Checked metadata before its upload.
pub(super) type HostRequest =
    request::Prepared<JointRows, KeySpans, TextRows, AudioRows, VideoRows>;
pub(super) type Inputs = request::Inputs<JointRows, KeySpans, TextRows, AudioRows, VideoRows>;
/// Refined text rows of each chip.
pub(super) type Text = HbmTensor<bf16, Chips, m![TextRows, Width]>;

/// One prompt placed on the chips, which every denoising step of its request reads.
pub(crate) struct Request {
    pub(super) packing: Packing,
    pub(super) inputs: Inputs,
    pub(super) text: Text,
}

type Coefficients =
    HbmTensor<bf16, Chips, m![{ Symbol<Pieces<JointRows, PARTS>> }, { Symbol<flash::Head> }]>;

/// Counts a request uploads one by one: 4 of spans, 1 of blocks, 4 of keys with 3 for each run,
/// and 10 of rows.
const COUNTS: usize = 19 + 3 * KEY_RUNS;

impl Request {
    /// Bytes a chip gives up for one request.
    pub(super) fn bytes(device: &Device) -> usize {
        let metadata = Self::metadata_bytes(device);
        metadata + occupied(device, [Text::size()])
    }

    fn metadata_bytes(device: &Device) -> usize {
        let tables = [
            Coefficients::size(),
            Coefficients::size(),
            flash::Visible::<KeySpans, Chips>::size(),
        ];
        let counts = [Value::<Chips>::size(); COUNTS];
        occupied(device, tables.into_iter().chain(counts))
    }
}

/// Uploads one checked metadata set before any launch reads it.
pub(super) async fn upload(host: HostRequest, device: &mut Device) -> Result<Inputs, Error> {
    let blocks = host.blocks().upload(device).await?;
    let rows = RowInputs::upload(device, host.rows()).await?;
    let ([low, high], visible) = host.into_coefficients();
    let low = low.to_hbm(&mut device.pdma).await?;
    let high = high.to_hbm(&mut device.pdma).await?;
    let visible = visible.to_hbm(&mut device.pdma).await?;
    Ok(Inputs::new(blocks, rows, Rotation { low, high }, visible))
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_kernels::models::diffusion::minimax_h3::packing::Capacity;
    use furiosa_opt_kernels::models::diffusion::minimax_h3::request::Envelope;

    /// The bytes reserved for a request's metadata are those its upload takes.
    #[tokio::test]
    async fn reserves_the_bytes_an_upload_takes() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let envelope = Envelope::<JointRows, KeySpans>::new(Capacity::default())?;
        let packing = envelope.check_maximum::<TextRows, AudioRows, VideoRows>()?;
        let positions = vec![[0.0; 3]; packing.key_count()];
        let host = HostRequest::new(&envelope, packing, &positions, 10_000.0)?;
        let before = device.memory().usage().available;
        let inputs = upload(host, &mut device).await?;
        let taken = before - device.memory().usage().available;
        assert_eq!(taken, Request::metadata_bytes(&device));
        drop(inputs);
        Ok(())
    }
}
