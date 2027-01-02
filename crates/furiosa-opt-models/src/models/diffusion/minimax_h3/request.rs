//! What the denoising steps of one prompt share: a [`Prompt`] packs it on the host alone, and a
//! [`Request`] holds it on the chips.

use super::{AudioRows, JointRows, KeySpans, TextRows, VideoRows, condition, layout, occupied};
use crate::{Error, Tensor};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    Rotation, RowInputs, RowPlan,
    denoiser::Denoiser,
    embeddings::{Chips, Latent as AudioLatent, Patch, Width},
    packing::{Capacity, Modality, PARTS, Packing},
    request::{self, BlockSpans, Envelope, KEY_RUNS, RotarySource, VisibleSource},
};
use furiosa_opt_kernels::ops::{attention::flash, collective::Pieces};
use furiosa_opt_kernels::tensor::{memory::Dram, scalar::Value};
use furiosa_opt_std::prelude::*;
use std::sync::{Mutex, PoisonError};
use tokio::sync::OnceCell;

type VideoOffsets = HbmTensor<i32, Chips, m![VideoRows]>;
type AudioOffsets = HbmTensor<i32, Chips, m![AudioRows]>;

/// One prompt packed on the host: the values its placement copies, and its encoded rows.
pub(crate) struct Prompt {
    packing: Packing,
    blocks: BlockSpans<JointRows, KeySpans>,
    rows: RowPlan<JointRows, TextRows, AudioRows, VideoRows>,
    rotation: [RotarySource<JointRows>; 2],
    visible: VisibleSource<KeySpans>,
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
        let envelope = Envelope::new(Capacity::default())?;
        let prepared = Prepared::new(&envelope, packing, positions, theta)?;
        let rows = *prepared.rows();
        let (rotation, visible) = prepared.into_coefficients();
        Ok(Self {
            packing,
            blocks: BlockSpans::new(packing)?,
            rows,
            rotation,
            visible,
            condition,
        })
    }

    /// Copies the metadata to `device`, which refines the prompt's rows when a step first reads
    /// them.
    pub(crate) async fn to_device(&self, device: &mut Device) -> Result<Request, Error> {
        Ok(Request {
            packing: self.packing,
            inputs: self.upload(device).await?,
            video_offsets: upload_offsets::<VideoRows>(
                device,
                self.packing,
                Modality::Video,
                Patch::SIZE,
            )
            .await?,
            audio_offsets: upload_offsets::<AudioRows>(
                device,
                self.packing,
                Modality::Audio,
                AudioLatent::SIZE,
            )
            .await?,
            condition: Mutex::new(Some(self.condition.clone())),
            text: OnceCell::new(),
        })
    }

    async fn upload(&self, device: &mut Device) -> Result<Inputs, Error> {
        let blocks = self.blocks.upload(device).await?;
        let rows = RowInputs::upload(device, &self.rows).await?;
        let [low, high] = &self.rotation;
        let low = low.to_hbm(&mut device.pdma).await?;
        let high = high.to_hbm(&mut device.pdma).await?;
        let visible = self.visible.to_hbm(&mut device.pdma).await?;
        Ok(Inputs::new(blocks, rows, Rotation { low, high }, visible))
    }
}

/// One prompt placed on the chips, which every denoising step of its request reads.
pub(crate) struct Request {
    packing: Packing,
    inputs: Inputs,
    video_offsets: VideoOffsets,
    audio_offsets: AudioOffsets,
    /// The encoded rows, released once they are refined: a step's memory does not count them.
    condition: Mutex<Option<Tensor>>,
    text: OnceCell<Text>,
}

impl Request {
    pub(super) fn packing(&self) -> Packing {
        self.packing
    }

    pub(super) fn inputs(&self) -> &Inputs {
        &self.inputs
    }

    pub(super) fn video_offsets(&self) -> &VideoOffsets {
        &self.video_offsets
    }

    pub(super) fn audio_offsets(&self) -> &AudioOffsets {
        &self.audio_offsets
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
            Coefficients::size(),
            Coefficients::size(),
            flash::Visible::<KeySpans, Chips>::size(),
            VideoOffsets::size(),
            AudioOffsets::size(),
        ];
        let counts = [Value::<Chips>::size(); COUNTS];
        occupied(device, tables.into_iter().chain(counts))
    }
}

pub(super) type Inputs = request::Inputs<JointRows, KeySpans, TextRows, AudioRows, VideoRows>;
type Prepared = request::Prepared<JointRows, KeySpans, TextRows, AudioRows, VideoRows>;
/// Refined text rows of each chip.
pub(super) type Text = HbmTensor<bf16, Chips, m![TextRows, Width]>;

type Coefficients =
    HbmTensor<bf16, Chips, m![{ Symbol<Pieces<JointRows, PARTS>> }, { Symbol<flash::Head> }]>;

/// Counts a request uploads one by one: 4 of spans, 1 of blocks, 4 of keys with 3 for each run,
/// and 10 of rows.
const COUNTS: usize = 19 + 3 * KEY_RUNS;

/// Upload source-row byte offsets that pack a canonical modality tensor into the chip layout.
async fn upload_offsets<R: AxisName>(
    device: &mut Device,
    packing: Packing,
    modality: Modality,
    width: usize,
) -> Result<HbmTensor<i32, Chips, m![R]>, Error> {
    let (count, span_start) = layout::media_geometry::<R>(packing, modality)?;
    let row_bytes = width * size_of::<f32>();
    let sentinel = i32::try_from(count * row_bytes)
        .map_err(|_| Error::InvalidInput("H3 media offsets exceed I32".into()))?;
    let mut offsets = vec![sentinel; PARTS * R::SIZE];
    for source in 0..count {
        let destination = layout::part_row::<R>(packing, modality, source, span_start);
        offsets[destination] = i32::try_from(source * row_bytes)
            .map_err(|_| Error::InvalidInput("H3 media offsets exceed I32".into()))?;
    }
    Ok(HostTensor::<i32, m![{ Chips }, R]>::from_vec(offsets)
        .to_hbm(&mut device.pdma)
        .await?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dtype;
    use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Condition;

    /// The bytes reserved for a request's metadata are those its placement takes.
    #[tokio::test]
    async fn reserves_placement_bytes() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let envelope = Envelope::<JointRows, KeySpans>::new(Capacity::default())?;
        let packing = envelope.check_maximum::<TextRows, AudioRows, VideoRows>()?;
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
