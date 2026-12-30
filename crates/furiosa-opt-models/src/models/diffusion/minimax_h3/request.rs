//! What the denoising steps of one prompt share: a [`Prompt`] packs it on the host alone, and a
//! [`Request`] holds it on the chips.

use super::packing::{Capacity, Packing};
use super::{AudioRows, JointRows, TextRows, VideoRows, condition, occupied, prepared};
use crate::{Error, Tensor};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    RowInputs,
    block::{self, mapping},
    denoiser::Denoiser,
    embeddings::{Chips, Width},
};
use furiosa_opt_kernels::tensor::{memory::Dram, scalar::Value};
use furiosa_opt_std::prelude::*;
use std::sync::{Mutex, PoisonError};
use tokio::sync::OnceCell;

/// The longest prompt's packing, refused unless the compiled rows hold it.
pub(super) fn longest() -> Result<Packing, Error> {
    let capacity = Capacity::default();
    let packing = capacity.pack(capacity.max_text())?;
    Prepared::layout(packing)?;
    Ok(packing)
}

/// One prompt packed on the host: the values its placement copies, and its encoded rows.
pub(crate) struct Prompt {
    prepared: Prepared,
    condition: Tensor,
}

impl Prompt {
    /// Packs the metadata of `packing`, whose rows lie at `positions` that rotate by `theta`.
    pub(super) fn new(
        packing: Packing,
        positions: &[[f64; 3]],
        theta: f32,
        condition: Tensor,
    ) -> Result<Self, Error> {
        Ok(Self {
            prepared: Prepared::new(packing, positions, theta)?,
            condition,
        })
    }

    /// Copies the metadata to `device`, which refines the prompt's rows when a step first reads
    /// them.
    pub(crate) async fn to_device(&self, device: &mut Device) -> Result<Request, Error> {
        Ok(Request {
            packing: self.prepared.packing(),
            rows: Rows::upload(device, self.prepared.rows()).await?,
            joint: self.prepared.upload_joint(device).await?,
            condition: Mutex::new(Some(self.condition.clone())),
            text: OnceCell::new(),
        })
    }
}

/// One prompt placed on the chips, which every denoising step of its request reads.
pub(crate) struct Request {
    packing: Packing,
    rows: Rows,
    joint: block::Request,
    /// The encoded rows, released once they are refined: a step's memory does not count them.
    condition: Mutex<Option<Tensor>>,
    text: OnceCell<Text>,
}

impl Request {
    pub(super) fn packing(&self) -> Packing {
        self.packing
    }

    /// The rows each modality takes in the joint rows.
    pub(super) fn rows(&self) -> &Rows {
        &self.rows
    }

    /// What the joint blocks read of the request.
    pub(super) fn joint(&self) -> &block::Request {
        &self.joint
    }

    /// The prompt's rows, which `weights` refine on the first call.
    pub(super) async fn text(
        &self,
        weights: &Denoiser<Dram>,
        device: &mut Device,
    ) -> Result<&Text, Error> {
        let held = || {
            self.condition
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        let refine = || async move {
            let condition =
                (held().clone()).expect("a request holds its encoded rows until they are refined");
            let text = condition::refine(weights, device, self.packing, &condition).await?;
            *held() = None;
            Ok::<_, Error>(text)
        };
        self.text.get_or_try_init(refine).await
    }

    /// Bytes a chip gives up for one request.
    pub(super) fn bytes(device: &Device) -> usize {
        let metadata = Self::metadata_bytes(device);
        metadata + occupied(device, [Text::size()])
    }

    fn metadata_bytes(device: &Device) -> usize {
        let tables = [
            mapping::Rotation::size(),
            mapping::Rotation::size(),
            mapping::Visible::size(),
            mapping::Keep::size(),
            block::TimeHbm::size(),
        ];
        let counts = [Value::<Chips>::size(); COUNTS];
        occupied(device, tables.into_iter().chain(counts))
    }
}

pub(super) type Rows = RowInputs<JointRows, TextRows, AudioRows, VideoRows, Chips>;
type Prepared = prepared::Prepared<JointRows, TextRows, AudioRows, VideoRows>;
/// Refined text rows of each chip.
pub(super) type Text = HbmTensor<bf16, Chips, m![TextRows, Width]>;

/// Counts a request uploads one by one: 10 of rows and 3 of the joint blocks.
const COUNTS: usize = 13;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dtype;
    use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Condition;

    /// The bytes reserved for a request's metadata are those its placement takes.
    #[tokio::test]
    async fn reserves_placement_bytes() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let packing = longest()?;
        let positions = vec![[0.0; 3]; packing.key_count()];
        let shape = vec![packing.text_tokens(), Condition::SIZE];
        let condition = Tensor::<crate::device::Dram>::empty(&device, shape, Dtype::Bf16)?;
        let prompt = Prompt::new(packing, &positions, 10_000.0, condition)?;
        let before = device.memory().usage().available;
        let request = prompt.to_device(&mut device).await?;
        let taken = before - device.memory().usage().available;
        assert_eq!(taken, Request::metadata_bytes(&device));
        drop(request);
        Ok(())
    }
}
