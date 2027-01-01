//! The encoders the registry lists: the launches of each that embed the media of a call.

use super::metadata::{Batch, ENVELOPES, ItemRows, Metadata};
use super::{Clip, Image};
use crate::Error;
use crate::checkpoint::{Load, Transfer, transfer};
use crate::models::arrays::Arrays;
use crate::models::{parameters, submit, typed};
use crate::tensor::{Rows, Tensor, accepted, alias, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::vision_language::gemma4::{
    Frames, LargeRows, Offsets, Patch, Patches, Samples, SmallRows, Text,
};
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use std::any::Any;
use std::sync::Arc;

/// What the calls of one vision encoder take and return, and the functions that run them.
#[derive(Debug)]
pub(crate) struct VisionOps {
    /// Values of an input row.
    pub(super) input: usize,
    /// Values of an output row.
    pub(super) output: usize,
    /// How its parameters move, read by a prefix and a quantization.
    pub(super) parameters: parameters::Ops,
    /// Packs the metadata of a call on the host alone.
    pub(super) pack: fn(&[Image]) -> Result<Metadata<host::Dram>, Error>,
    /// The rows of each input of a call on its loaded parameters.
    pub(super) forward:
        fn(&dyn Any, &mut Device, &[Image], &Metadata) -> Result<Vec<Tensor>, Error>,
}

type PatchInput<'x, 's, R> = (
    (
        &'x Patches<R>,
        &'x Offsets<R>,
        &'x Offsets<R>,
        &'x mut HbmTensor<bf16, Chip, m![R, Text]>,
    ),
    &'s mut ((), ()),
);

type FrameInput<'x, 's, R> = (
    (&'x Frames<R>, &'x mut HbmTensor<bf16, Chip, m![R, Text]>),
    &'s mut (),
);

impl VisionOps {
    /// Gemma 4's vision encoder, launched by `E`.
    pub(crate) const fn gemma4<E>() -> Self
    where
        E: Transfer<In<Dram> = E> + Send + Sync + 'static,
        E::In<host::Storage>: Load + 'static,
        E::In<host::Dram>: Send + Sync + 'static,
        for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
        for<'a, 'x, 's> E::In<&'a Dram>: Module<PatchInput<'x, 's, SmallRows>, Output = ()>
            + Module<PatchInput<'x, 's, LargeRows>, Output = ()>,
    {
        Self {
            input: Patch::SIZE,
            output: Text::SIZE,
            parameters: parameters::Ops::tree::<E, ()>(),
            pack: Metadata::pack,
            forward: embed_images::<E>,
        }
    }
}

/// As [`VisionOps`], those of one audio encoder, whose calls read no metadata.
#[derive(Debug)]
pub(crate) struct AudioOps {
    pub(super) input: usize,
    pub(super) output: usize,
    pub(super) parameters: parameters::Ops,
    pub(super) forward: fn(&dyn Any, &mut Device, &[Clip]) -> Result<Vec<Tensor>, Error>,
}

impl AudioOps {
    /// Gemma 4's audio encoder, launched by `E`.
    pub(crate) const fn gemma4<E>() -> Self
    where
        E: Transfer<In<Dram> = E> + Send + Sync + 'static,
        E::In<host::Storage>: Load + 'static,
        E::In<host::Dram>: Send + Sync + 'static,
        for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
        for<'a, 'x, 's> E::In<&'a Dram>: Module<FrameInput<'x, 's, SmallRows>, Output = ()>
            + Module<FrameInput<'x, 's, LargeRows>, Output = ()>,
    {
        Self {
            input: Samples::SIZE,
            output: Text::SIZE,
            parameters: parameters::Ops::tree::<E, ()>(),
            forward: embed_clips::<E>,
        }
    }
}

fn embed_images<E>(
    parameters: &dyn Any,
    device: &mut Device,
    images: &[Image],
    metadata: &Metadata,
) -> Result<Vec<Tensor>, Error>
where
    E: Transfer<In<Dram> = E> + 'static,
    for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Dram>: Module<PatchInput<'x, 's, SmallRows>, Output = ()>
        + Module<PatchInput<'x, 's, LargeRows>, Output = ()>,
{
    let (encoder, _) = typed::<(E, Arc<()>)>(parameters);
    let patches = (images.iter())
        .map(|image| Rows::<bf16, m![Patch]>::of(&image.patches))
        .collect::<Result<Vec<_>, _>>()?;
    if !(patches.iter().map(Rows::len)).eq(metadata.images.iter().copied()) {
        return Err(Error::InvalidInput(
            "the metadata was packed for other images".into(),
        ));
    }
    let mut views = metadata.arrays.unpack()?.into_iter();
    let run = |device: &mut Device, envelope, buffers: [&HbmBuffer; 2]| {
        let offsets = [Arrays::next(&mut views)?, Arrays::next(&mut views)?];
        match envelope {
            SmallRows::SIZE => launch_patches::<E, SmallRows>(encoder, device, buffers, &offsets),
            _ => launch_patches::<E, LargeRows>(encoder, device, buffers, &offsets),
        }
    };
    embed::<_, m![Text]>(device, &patches, &metadata.launches, ENVELOPES, run)
}

fn embed_clips<E>(
    parameters: &dyn Any,
    device: &mut Device,
    clips: &[Clip],
) -> Result<Vec<Tensor>, Error>
where
    E: Transfer<In<Dram> = E> + 'static,
    for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Dram>: Module<FrameInput<'x, 's, SmallRows>, Output = ()>
        + Module<FrameInput<'x, 's, LargeRows>, Output = ()>,
{
    let (encoder, _) = typed::<(E, Arc<()>)>(parameters);
    let frames = (clips.iter())
        .map(|clip| Rows::<bf16, m![Samples]>::of(&clip.frames))
        .collect::<Result<Vec<_>, _>>()?;
    let batches = Batch::pack(frames.iter().map(Rows::len), LargeRows::SIZE);
    let run = |device: &mut Device, envelope, buffers: [&HbmBuffer; 2]| match envelope {
        SmallRows::SIZE => launch_frames::<E, SmallRows>(encoder, device, buffers),
        _ => launch_frames::<E, LargeRows>(encoder, device, buffers),
    };
    embed::<_, m![Text]>(device, &frames, &batches, ENVELOPES, run)
}

/// The output rows of each of `media`, embedded in `batches`. A launch takes the smaller of the two
/// `envelopes` that holds its rows, and `run` submits it over its input and output buffers.
fn embed<Input: M, Text: M>(
    device: &mut Device,
    media: &[Rows<bf16, Input>],
    batches: &[Batch],
    envelopes: [usize; 2],
    mut run: impl FnMut(&mut Device, usize, [&HbmBuffer; 2]) -> Result<(), Error>,
) -> Result<Vec<Tensor>, Error> {
    let (row, text) = (Rows::<bf16, Input>::bytes(), Rows::<bf16, Text>::bytes());
    // Only an item larger than any launch is split, so only its rows are copied together.
    let mut outputs = (media.iter().map(Rows::len))
        .map(|count| {
            (count == 0 || count > envelopes[1])
                .then(|| HbmBuffer::alloc(device, count * text))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    for batch in batches {
        let envelope = batch.envelope(envelopes);
        let input = HbmBuffer::alloc(device, envelope * row)?;
        let (mut sources, mut targets) = (Vec::new(), Vec::new());
        for ItemRows { item, rows, at } in &batch.0 {
            sources.push(Rows::<bf16, Input>::new(
                media[*item].buffer(),
                rows.clone(),
            )?);
            targets.push(input.alias(at * row..(at + rows.len()) * row)?);
        }
        let filled = sources.iter().map(Rows::buffer).zip(&mut targets);
        drop(accepted(Box::pin(device.pdma.copy(filled).submit()))?);
        let output = HbmBuffer::alloc(device, envelope * text)?;
        run(device, envelope, [&input, &output])?;

        let (mut sources, mut targets) = (Vec::new(), Vec::new());
        for ItemRows { item, rows, at } in &batch.0 {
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
            let copy = device.pdma.copy(sources.iter().zip(&mut targets)).submit();
            drop(accepted(Box::pin(copy))?);
        }
    }
    (outputs.into_iter().zip(media))
        .map(|(output, rows)| {
            let output = output.expect("the launches embed every item");
            Rows::<bf16, Text>::new(&output, 0..rows.len())?.into_tensor::<Chip>()
        })
        .collect()
}

/// The launch of `R` patches from `input` at the offsets `x` and `y`, which writes `output`.
fn launch_patches<E, R>(
    encoder: &E,
    device: &mut Device,
    [input, output]: [&HbmBuffer; 2],
    [x, y]: &[HbmBuffer; 2],
) -> Result<(), Error>
where
    E: Transfer<In<Dram> = E>,
    R: AxisName + Send + Sync,
    for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Dram>: Module<PatchInput<'x, 's, R>, Output = ()>,
{
    let (x, y): (Offsets<R>, Offsets<R>) = (alias(x, ..)?, alias(y, ..)?);
    let patches: Patches<R> = alias(input, ..)?;
    let mut rows: HbmTensor<bf16, Chip, m![R, Text]> = alias(output, ..)?;
    let model = transfer::borrow::<E>(encoder);
    let input = (&patches, &x, &y, &mut rows);
    submit(device, &model, (input, &mut ((), ())), &mut ())
}

/// The launch of `R` frames from `input`, which writes `output`.
fn launch_frames<E, R>(
    encoder: &E,
    device: &mut Device,
    [input, output]: [&HbmBuffer; 2],
) -> Result<(), Error>
where
    E: Transfer<In<Dram> = E>,
    R: AxisName + Send + Sync,
    for<'a> E::In<&'a Dram>: DeviceSend + Send + Sync,
    for<'a, 'x, 's> E::In<&'a Dram>: Module<FrameInput<'x, 's, R>, Output = ()>,
{
    let frames: Frames<R> = alias(input, ..)?;
    let mut rows: HbmTensor<bf16, Chip, m![R, Text]> = alias(output, ..)?;
    let model = transfer::borrow::<E>(encoder);
    submit(device, &model, ((&frames, &mut rows), &mut ()), &mut ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dtype, device};

    /// Each input gets back its own rows in order: packed with others, split over launches or none.
    #[tokio::test]
    async fn returns_the_rows_of_each_input() -> Result<(), Error> {
        axes![Width = 64];
        let envelopes = [2, 4];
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
        let batches = Batch::pack(media.iter().map(Rows::len), envelopes[1]);
        let mut taken = Vec::new();
        let run = |device: &mut Device, envelope, [input, output]: [&HbmBuffer; 2]| {
            taken.push(envelope);
            let mut output = output.alias(..)?;
            let copy = device.pdma.copy([(input, &mut output)]).submit();
            drop(accepted(Box::pin(copy))?);
            Ok(())
        };
        let outputs = embed::<_, m![Width]>(&mut device, &media, &batches, envelopes, run)?;
        assert_eq!(taken, [4, 4, 4, 2]);
        assert_eq!(outputs.len(), inputs.len());
        for ((values, _), output) in inputs.iter().zip(outputs) {
            assert_eq!(output.shape(), [values.len() / 128, 64]);
            assert_eq!(output.to_host(&mut device).await?.bytes()?, values);
        }
        Ok(())
    }
}
