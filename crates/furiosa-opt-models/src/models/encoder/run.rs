//! The encoders the registry lists: the launches of each that embed the media of a call.

use super::metadata::{Batch, ItemRows, Metadata};
use super::{Clip, Image};
use crate::Error;
use crate::checkpoint::{Checkpoint, Load, Transfer, transfer};
use crate::models::packed::ArrayPack;
use crate::models::{parameters, submit, typed};
use crate::registry::Entry;
use crate::tensor::{Rows, Tensor, alias, copy_buffers, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::modules::multimodal;
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use std::any::Any;
use std::sync::Arc;

/// What the calls of one vision encoder take and return, and the functions of its type that run
/// them.
#[derive(Debug)]
pub(crate) struct VisionProgram {
    /// Values of an input row.
    pub(super) input: usize,
    /// Values of an output row.
    pub(super) output: usize,
    /// How its parameters move, read by a prefix and a quantization.
    pub(super) ops: &'static parameters::Ops,
    /// Packs the metadata of a call on the host alone.
    pub(super) pack: fn(&[Image]) -> Result<Metadata<host::Dram>, Error>,
    /// The rows of each input of a call on its loaded parameters.
    pub(super) forward:
        fn(&dyn Any, &mut Device, &[Image], &Metadata) -> Result<Vec<Tensor>, Error>,
}

/// As [`VisionProgram`], that of one audio encoder, whose calls read no metadata.
#[derive(Debug)]
pub(crate) struct AudioProgram {
    pub(super) input: usize,
    pub(super) output: usize,
    pub(super) ops: &'static parameters::Ops,
    pub(super) forward: fn(&dyn Any, &mut Device, &[Clip]) -> Result<Vec<Tensor>, Error>,
}

type LaunchTensor<R, W> = HbmTensor<bf16, Chip, m![R, W]>;
type Offsets<R> = HbmTensor<i32, Chip, m![R]>;

type VisionInput<'x, 's, E, R> = (
    (
        &'x LaunchTensor<R, <E as multimodal::Vision>::Patch>,
        &'x Offsets<R>,
        &'x Offsets<R>,
        &'x mut LaunchTensor<R, <E as multimodal::RowEncoder>::Text>,
    ),
    &'s mut <E as multimodal::Vision>::VisionState,
);

type AudioInput<'x, 's, E, R> = (
    (
        &'x LaunchTensor<R, <E as multimodal::Audio>::Samples>,
        &'x mut LaunchTensor<R, <E as multimodal::RowEncoder>::Text>,
    ),
    &'s mut <E as multimodal::Audio>::AudioState,
);

impl Entry<VisionProgram> {
    /// The vision path of `E`.
    pub(crate) const fn vision<E>(
        architecture: &'static str,
        size: &'static str,
        check: fn(&Checkpoint) -> Result<(), Error>,
    ) -> Self
    where
        E: multimodal::Vision + Transfer<In<Dram> = E> + Send + Sync + 'static,
        E::In<host::Storage>: Load + 'static,
        E::In<host::Dram>: Send + Sync + 'static,
        for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
        for<'a, 'x, 's> E::In<&'a Dram>: Module<VisionInput<'x, 's, E, E::SmallRows>, Output = ()>
            + Module<VisionInput<'x, 's, E, E::LargeRows>, Output = ()>,
    {
        // Input rows hold values, and the small launch, of at least one row, fits the large one.
        const {
            assert!(E::Patch::SIZE > 0 && E::SmallRows::SIZE > 0);
            assert!(E::SmallRows::SIZE <= E::LargeRows::SIZE);
        }
        Self {
            architecture,
            size,
            chips: Chip::SIZE,
            scope: "",
            check,
            quantizes: false,
            program: VisionProgram {
                input: E::Patch::SIZE,
                output: E::Text::SIZE,
                ops: const { &parameters::Ops::tree::<E, ()>() },
                pack: Metadata::images::<E>,
                forward: embed_vision::<E>,
            },
        }
    }
}

impl Entry<AudioProgram> {
    /// The audio path of `E`.
    pub(crate) const fn audio<E>(
        architecture: &'static str,
        size: &'static str,
        check: fn(&Checkpoint) -> Result<(), Error>,
    ) -> Self
    where
        E: multimodal::Audio + Transfer<In<Dram> = E> + Send + Sync + 'static,
        E::In<host::Storage>: Load + 'static,
        E::In<host::Dram>: Send + Sync + 'static,
        for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
        for<'a, 'x, 's> E::In<&'a Dram>: Module<AudioInput<'x, 's, E, E::SmallRows>, Output = ()>
            + Module<AudioInput<'x, 's, E, E::LargeRows>, Output = ()>,
    {
        // Input rows hold values, and the small launch, of at least one row, fits the large one.
        const {
            assert!(E::Samples::SIZE > 0 && E::SmallRows::SIZE > 0);
            assert!(E::SmallRows::SIZE <= E::LargeRows::SIZE);
        }
        Self {
            architecture,
            size,
            chips: Chip::SIZE,
            scope: "",
            check,
            quantizes: false,
            program: AudioProgram {
                input: E::Samples::SIZE,
                output: E::Text::SIZE,
                ops: const { &parameters::Ops::tree::<E, ()>() },
                forward: embed_audio::<E>,
            },
        }
    }
}

fn embed_vision<E>(
    parameters: &dyn Any,
    device: &mut Device,
    images: &[Image],
    metadata: &Metadata,
) -> Result<Vec<Tensor>, Error>
where
    E: multimodal::Vision + Transfer<In<Dram> = E> + 'static,
    for<'b> E::In<&'b Dram>: DeviceSend + Send + Sync,
    for<'b, 'x, 's> E::In<&'b Dram>: Module<VisionInput<'x, 's, E, E::SmallRows>, Output = ()>
        + Module<VisionInput<'x, 's, E, E::LargeRows>, Output = ()>,
{
    let (encoder, _) = typed::<(E, Arc<()>)>(parameters);
    let patches = (images.iter())
        .map(|image| Rows::<bf16, Symbol<E::Patch>>::of(&image.patches))
        .collect::<Result<Vec<_>, _>>()?;
    if !(patches.iter().map(Rows::len)).eq(metadata.images.iter().copied()) {
        return Err(Error::InvalidInput(
            "the metadata was packed for other images".into(),
        ));
    }
    let mut views = metadata.arrays.unpack()?.into_iter();
    let envelopes = [E::SmallRows::SIZE, E::LargeRows::SIZE];
    let run = |device: &mut Device, envelope, buffers: [&HbmBuffer; 2]| {
        let offsets = [
            ArrayPack::next_view(&mut views)?,
            ArrayPack::next_view(&mut views)?,
        ];
        if envelope == E::SmallRows::SIZE {
            embed_patches::<E, E::SmallRows>(encoder, device, buffers, &offsets)
        } else {
            embed_patches::<E, E::LargeRows>(encoder, device, buffers, &offsets)
        }
    };
    embed::<_, Symbol<E::Text>>(device, &patches, &metadata.launches, envelopes, run)
}

fn embed_audio<E>(
    parameters: &dyn Any,
    device: &mut Device,
    clips: &[Clip],
) -> Result<Vec<Tensor>, Error>
where
    E: multimodal::Audio + Transfer<In<Dram> = E> + 'static,
    for<'b> E::In<&'b Dram>: DeviceSend + Send + Sync,
    for<'b, 'x, 's> E::In<&'b Dram>: Module<AudioInput<'x, 's, E, E::SmallRows>, Output = ()>
        + Module<AudioInput<'x, 's, E, E::LargeRows>, Output = ()>,
{
    let (encoder, _) = typed::<(E, Arc<()>)>(parameters);
    let frames = (clips.iter())
        .map(|clip| Rows::<bf16, Symbol<E::Samples>>::of(&clip.frames))
        .collect::<Result<Vec<_>, _>>()?;
    let batches = Batch::pack(frames.iter().map(Rows::len), E::LargeRows::SIZE);
    let envelopes = [E::SmallRows::SIZE, E::LargeRows::SIZE];
    let run = |device: &mut Device, envelope, buffers: [&HbmBuffer; 2]| {
        if envelope == E::SmallRows::SIZE {
            embed_frames::<E, E::SmallRows>(encoder, device, buffers)
        } else {
            embed_frames::<E, E::LargeRows>(encoder, device, buffers)
        }
    };
    embed::<_, Symbol<E::Text>>(device, &frames, &batches, envelopes, run)
}

/// The output rows of each of `media`, embedded in `batches`. A launch takes the smaller of the two
/// `envelopes` that holds its rows, and `run` submits it over its input and output buffers.
fn embed<Input: M, Text: M>(
    device: &mut Device,
    media: &[Rows<bf16, Input>],
    batches: &[Batch],
    [small, large]: [usize; 2],
    mut run: impl FnMut(&mut Device, usize, [&HbmBuffer; 2]) -> Result<(), Error>,
) -> Result<Vec<Tensor>, Error> {
    let (row, text) = (Rows::<bf16, Input>::bytes(), Rows::<bf16, Text>::bytes());
    // Only an item larger than any launch is split, so only its rows are copied together.
    let mut outputs = (media.iter().map(Rows::len))
        .map(|count| {
            (count == 0 || count > large)
                .then(|| HbmBuffer::alloc(device, count * text))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    for batch in batches {
        let envelope = if batch.rows <= small { small } else { large };
        let input = HbmBuffer::alloc(device, envelope * row)?;
        let (mut sources, mut targets) = (Vec::new(), Vec::new());
        for ItemRows { item, rows, at } in &batch.items {
            sources.push(Rows::<bf16, Input>::new(
                media[*item].buffer(),
                rows.clone(),
            )?);
            targets.push(input.alias(at * row..(at + rows.len()) * row)?);
        }
        copy_buffers(device, sources.iter().map(Rows::buffer).zip(&mut targets)).map(drop)?;
        let output = HbmBuffer::alloc(device, envelope * text)?;
        run(device, envelope, [&input, &output])?;

        let (mut sources, mut targets) = (Vec::new(), Vec::new());
        for ItemRows { item, rows, at } in &batch.items {
            let written = Rows::<bf16, Text>::new(&output, *at..at + rows.len())?.into_buffer();
            match &mut outputs[*item] {
                Some(split) => {
                    sources.push(written);
                    targets.push(split.alias(rows.start * text..rows.end * text)?);
                }
                whole => *whole = Some(written),
            }
        }
        if !sources.is_empty() {
            copy_buffers(device, sources.iter().zip(&mut targets)).map(drop)?;
        }
    }
    (outputs.into_iter().zip(media))
        .map(|(output, rows)| {
            let output = output.expect("the launches embed every item");
            Rows::<bf16, Text>::new(&output, 0..rows.len())?.into_tensor::<Chip>()
        })
        .collect()
}

fn embed_patches<E, R>(
    encoder: &E,
    device: &mut Device,
    [input, output]: [&HbmBuffer; 2],
    [x, y]: &[HbmBuffer; 2],
) -> Result<(), Error>
where
    E: multimodal::Vision + Transfer<In<Dram> = E>,
    R: AxisName + Send + Sync,
    for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Dram>: Module<VisionInput<'x, 's, E, R>, Output = ()>,
{
    let x: Offsets<R> = alias(x, ..)?;
    let y: Offsets<R> = alias(y, ..)?;
    let patches: LaunchTensor<R, E::Patch> = alias(input, ..)?;
    let mut rows: LaunchTensor<R, E::Text> = alias(output, ..)?;
    let model = transfer::borrow::<E>(encoder);
    let input = (&patches, &x, &y, &mut rows);
    let mut state = E::VisionState::default();
    submit(device, &model, (input, &mut state), &mut ())
}

fn embed_frames<E, R>(
    encoder: &E,
    device: &mut Device,
    [input, output]: [&HbmBuffer; 2],
) -> Result<(), Error>
where
    E: multimodal::Audio + Transfer<In<Dram> = E>,
    R: AxisName + Send + Sync,
    for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Dram>: Module<AudioInput<'x, 's, E, R>, Output = ()>,
{
    let frames: LaunchTensor<R, E::Samples> = alias(input, ..)?;
    let mut rows: LaunchTensor<R, E::Text> = alias(output, ..)?;
    let model = transfer::borrow::<E>(encoder);
    let mut state = E::AudioState::default();
    submit(device, &model, ((&frames, &mut rows), &mut state), &mut ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dtype, device};

    /// Each input gets back its own rows in order: packed with others, split over launches or none.
    #[tokio::test]
    async fn returns_the_rows_of_each_input() -> Result<(), Error> {
        axes![Width = 64];
        const ENVELOPES: [usize; 2] = [2, 4];
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let mut inputs = Vec::new();
        for (at, count) in [1, 2, 0, 9, 1].into_iter().enumerate() {
            let values = (0..count * Width::SIZE * 2).map(|byte| (at * 50 + byte / 128) as u8);
            let values: Vec<u8> = values.collect();
            let host = Tensor::<host::Dram>::from_bytes(&values, vec![count, 64], Dtype::Bf16)?;
            let placed: Tensor<device::Dram> = host.to_device(&mut device).await?;
            inputs.push((values, Rows::<bf16, m![Width]>::of(&placed)?));
        }
        let media: Vec<_> = inputs.iter().map(|(_, rows)| rows.clone()).collect();
        let batches = Batch::pack(media.iter().map(Rows::len), ENVELOPES[1]);
        let mut taken = Vec::new();
        let run = |device: &mut Device, envelope, [input, output]: [&HbmBuffer; 2]| {
            taken.push(envelope);
            let mut output = output.alias(..)?;
            Ok(copy_buffers(device, [(input, &mut output)]).map(drop)?)
        };
        let outputs = embed::<_, m![Width]>(&mut device, &media, &batches, ENVELOPES, run)?;
        assert_eq!(taken, [4, 4, 4, 2]);
        assert_eq!(outputs.len(), inputs.len());
        for ((values, _), output) in inputs.iter().zip(outputs) {
            assert_eq!(output.shape(), [values.len() / 128, 64]);
            assert_eq!(output.to_host(&mut device).await?.bytes()?, values);
        }
        Ok(())
    }
}
