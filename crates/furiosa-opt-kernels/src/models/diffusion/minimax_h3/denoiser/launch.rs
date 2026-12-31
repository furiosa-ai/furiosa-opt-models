//! The separately launched H3 denoising stages, each run by the weights it reads.

use crate::Module;
use crate::functional::attention::flash;
use crate::functional::embedding::gather::RowStorage;
use crate::functional::shape::packed::{RowInputs, Span, Timestep};
use crate::functional::shape::{cat, reshape};
use crate::models::diffusion::minimax_h3::{
    denoiser,
    embeddings::{self, Chips, Condition as Encoded, Latent, Patch, Width},
    transformer,
};
use crate::modules::attention;
use crate::modules::indexing::Gather;
use crate::tensor::live::{Live, Rows};
use crate::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;

/// Joined text/audio/video hidden rows on the pipeline's four chips.
pub type Hidden<R> = HbmTensor<bf16, Chips, m![R, Width]>;
/// FP32 video patches or velocities.
pub type Video<R> = HbmTensor<f32, Chips, m![R, Patch]>;
/// FP32 audio latents or velocities.
pub type Audio<R> = HbmTensor<f32, Chips, m![R, Latent]>;
/// FP32 `[64, 8]` timesteps, with video and audio in column zero of rows zero and one.
pub type Times = HbmTensor<f32, Chips, m![{ Symbol<Rows<64>> }, 1 # 8]>;

/// Encoder row storage and checked gather offsets, including a zero-padding row.
pub type EncoderRows<'a, R> = (
    &'a RowStorage<Encoded, bf16, Chips>,
    &'a HbmTensor<i32, Chips, m![R]>,
);

impl<'i, R: AxisName> Module<EncoderRows<'i, R>>
    for embeddings::Text<Encoded, Width, Chips, &Dram>
{
    type Output = Hidden<R>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(&self, device: &mut Device, source: EncoderRows<'i, R>) -> Self::Output {
        let encoded = Gather.forward(device, source);
        self.forward(device, &encoded)
    }
}

impl<'e, const N: usize, K: AxisName>
    Module<(
        Hidden<Span<N, N>>,
        &'e flash::Visible<K, Chips>,
        &'e flash::KeyCount<K, Chips>,
    )> for transformer::RefinerLayer<Width, transformer::Attended, transformer::Expanded, &Dram>
{
    type Output = Hidden<Span<N, N>>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        (input, mask, bound): (
            Hidden<Span<N, N>>,
            &'e flash::Visible<K, Chips>,
            &'e flash::KeyCount<K, Chips>,
        ),
    ) -> Self::Output {
        let context = attention::Context {
            positions: (),
            write: (),
            read: (mask, bound),
        };
        self.forward(device, (input, &context))
    }
}

/// The two embedded timesteps retained beside the block loop.
pub type EmbeddedTime = HbmTensor<f32, Chips, m![Timestep, { Symbol<embeddings::Time> }]>;
/// Timesteps, input media and the request's conditioned text rows.
pub type StepInput<'a, T, A, V> = (&'a Times, (&'a Video<V>, &'a Audio<A>), &'a Hidden<T>);

impl<'i, 'e, R: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(StepInput<'i, T, A, V>, &'e RowInputs<R, T, A, V, Chips>)>
    for denoiser::Embeddings<&Dram>
{
    type Output = (Hidden<R>, EmbeddedTime);

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        ((times, (video, audio), text), rows): (
            StepInput<'i, T, A, V>,
            &'e RowInputs<R, T, A, V, Chips>,
        ),
    ) -> Self::Output {
        let embedded = self.time_embedder.forward(device, times);
        let time = reshape(
            device,
            Live::all().subrange(0, Timestep::SIZE).with(&embedded),
        );
        let video = self.video_patch_proj.forward(device, video);
        let audio = self.audio_patch_proj.forward(device, audio);
        let hidden = cat(device, ((text, &audio, &video), &rows.read())).into_value();
        (hidden, time)
    }
}

impl<'i, 'e, R: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(
        (&'i Hidden<R>, &'i EmbeddedTime),
        &'e RowInputs<R, T, A, V, Chips>,
    )> for denoiser::Heads<&Dram>
{
    type Output = (Video<V>, Audio<A>);

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        ((hidden, time), rows): (
            (&'i Hidden<R>, &'i EmbeddedTime),
            &'e RowInputs<R, T, A, V, Chips>,
        ),
    ) -> Self::Output {
        let layout = rows.read();
        let (mut video, mut audio) = (HbmTensor::new(), HbmTensor::new());
        layout.extract_into::<2, V, _, _>(device, hidden, &mut video);
        layout.extract_into::<1, A, _, _>(device, hidden, &mut audio);
        let heads = &self.0;
        let video = heads.video.forward(device, (&video, time));
        let audio = heads.audio.forward(device, (&audio, time));
        (video, audio)
    }
}
