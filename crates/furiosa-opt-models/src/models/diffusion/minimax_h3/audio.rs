//! Audio decoding on the pipeline's four-chip device.
//!
//! HBM gathers pack channel-major latents into time-major rows; the decoder and per-channel
//! waveform trim stay on device. Only the final API output crosses back to the host.

use super::{occupied, replicate};
use crate::Error;
use crate::checkpoint::config::minimax_h3::Statistics;
use crate::checkpoint::transfer::{borrow, download, load_device, overwrite, replace};
use crate::checkpoint::{Delta, Host};
use crate::models::forward;
#[cfg(test)]
use crate::tensor::host;
use crate::tensor::{Dtype, Tensor, device};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    audio, embeddings::Chips, packing::AUDIO_TOKENS,
};
use furiosa_opt_kernels::ops::convolution::{
    frames::{Stereo, Window},
    input::Latent as Channels,
};
use furiosa_opt_kernels::ops::{
    index::gather::Gather,
    pointwise::{add::Add, multiply::Multiply},
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::sync::Arc;

/// Contiguous FP32 architecture latents, before time-major packing and allocation padding.
const INPUT_SHAPE: [usize; 3] = [Stereo::SIZE, Channels::SIZE, audio::Latent::SAMPLES];
const PACKED_INPUT_SHAPE: [usize; 2] = [AUDIO_TOKENS, Channels::SIZE];

/// Contiguous FP32 waveform layout returned by `decode`, with allocation padding removed.
pub(super) const OUTPUT_SHAPE: [usize; 3] = [Stereo::SIZE, 1, audio::Samples::SAMPLES];

axes![
    LatentValues = 13248,
    LiveValues = 13248,
    LivePerChannel = 6624,
    PackedPerChannel = 6656,
    PackedValues = 13312,
    ScalarAxis = 1,
    LiveSamples = 165600,
];

type AudioSamples = audio::Samples;

#[device(chip = 4)]
fn gather_audio_latents(
    device: &mut Device,
    source: &HbmTensor<f32, Chips, m![LatentValues, ScalarAxis]>,
    offsets: &HbmTensor<i32, Chips, m![LiveValues]>,
) -> HbmTensor<f32, Chips, m![LiveValues, ScalarAxis]> {
    Gather.forward(device, (source, offsets))
}

/// Expand the audio wrapper's channel statistics over its contiguous stereo/time/channel layout.
fn latent_statistics(statistics: &Statistics<32>) -> (Vec<f32>, Vec<f32>) {
    let mut std = Vec::with_capacity(LatentValues::SIZE);
    let mut mean = Vec::with_capacity(LatentValues::SIZE);
    for _ in 0..Stereo::SIZE {
        for _ in 0..audio::Latent::SAMPLES {
            for channel in 0..Channels::SIZE {
                std.push(statistics.std[channel] as f32);
                mean.push(statistics.mean[channel] as f32);
            }
        }
    }
    (std, mean)
}

/// Internal component view; an exposed view additionally retains the complete pipeline owner.
pub(super) struct Decoder {
    model: audio::Decoder<Chips, Dram>,
    pack_offsets: Arc<HbmTensor<i32, Chips, m![LiveValues]>>,
    packed_offsets: Arc<HbmTensor<i32, Chips, m![LiveValues]>>,
    latent_std: Arc<HbmTensor<f32, Chips, m![LatentValues]>>,
    latent_mean: Arc<HbmTensor<f32, Chips, m![LatentValues]>>,
}

impl Decoder {
    /// Primes the four-chip audio decoder entry on `device` for already uploaded weights.
    pub(super) fn new(
        model: audio::Decoder<Chips, Dram>,
        statistics: &Statistics<32>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Loadable::<(&mut Device, &&audio::Decoder<Chips, &Dram>, &audio::Input)>::load(
            forward, device,
        )?;
        Loadable::<(
            &mut Device,
            &HbmTensor<f32, Chips, m![LatentValues, ScalarAxis]>,
            &HbmTensor<i32, Chips, m![LiveValues]>,
        )>::load(gather_audio_latents, device)?;
        let pack_offsets = replicate(HostTensor::<i32, m![LiveValues]>::from_vec(
            latent_pack_offsets(),
        ));
        let pack_offsets = Arc::new(load_device(&pack_offsets, device)?);
        let packed_offsets = replicate(HostTensor::<i32, m![LiveValues]>::from_vec(
            (0..LiveValues::SIZE)
                .map(|index| i32::try_from(index * size_of::<f32>()).expect("H3 offsets fit I32"))
                .collect::<Vec<_>>(),
        ));
        let packed_offsets = Arc::new(load_device(&packed_offsets, device)?);
        let (latent_std, latent_mean) = latent_statistics(statistics);
        let latent_std = Arc::new(load_device(
            &replicate(HostTensor::<f32, m![LatentValues]>::from_vec(latent_std)),
            device,
        )?);
        let latent_mean = Arc::new(load_device(
            &replicate(HostTensor::<f32, m![LatentValues]>::from_vec(latent_mean)),
            device,
        )?);
        Ok(Self {
            model,
            pack_offsets,
            packed_offsets,
            latent_std,
            latent_mean,
        })
    }

    /// Apply the pinned vLLM wrapper's `latent * std + mean` before the H3 VAE, entirely on HBM.
    pub(super) fn decoder_latent(
        &self,
        device: &mut Device,
        latent: &Tensor<device::Dram>,
    ) -> Result<Tensor<device::Dram>, Error> {
        if !latent.is_replicated()
            || latent.dtype() != Dtype::F32
            || latent.shape() != PACKED_INPUT_SHAPE
        {
            return Err(Error::InvalidInput(
                "audio latent normalization requires replicated float32 [414,32]".into(),
            ));
        }
        let source: HbmTensor<f32, Chips, m![LatentValues]> =
            crate::tensor::alias(latent.buffer(), ..).map_err(Error::from)?;
        let scaled = Multiply.forward(device, (&source, &*self.latent_std));
        let shifted = Add.forward(device, (&scaled, &*self.latent_mean));
        Tensor::<device::Dram>::new(
            device,
            shifted.into_buffer(),
            PACKED_INPUT_SHAPE.to_vec(),
            Dtype::F32,
        )
    }

    /// Pack checked HBM `[2,32,207]` latents as `[2,208,32]`, decode, and trim on HBM.
    pub(super) async fn decode(
        &self,
        device: &mut Device,
        latents: &Tensor<device::Dram>,
    ) -> Result<HbmTensor<f32, Chips, m![Stereo, LiveSamples]>, Error> {
        if latents.dtype() != Dtype::F32 || latents.shape() != INPUT_SHAPE {
            return Err(Error::InvalidInput(
                "audio decode requires contiguous float32 [2,32,207]".into(),
            ));
        }
        self.decode_with_offsets(device, latents, &self.pack_offsets)
            .await
    }

    /// Decode canonical `[stereo-time, channel]` FP32 HBM latents without a host layout conversion.
    pub(super) async fn decode_packed(
        &self,
        device: &mut Device,
        latents: &Tensor<device::Dram>,
    ) -> Result<HbmTensor<f32, Chips, m![Stereo, LiveSamples]>, Error> {
        if latents.dtype() != Dtype::F32 || latents.shape() != PACKED_INPUT_SHAPE {
            return Err(Error::InvalidInput(
                "audio decoding requires contiguous float32 [414,32] latents".into(),
            ));
        }
        self.decode_with_offsets(device, latents, &self.packed_offsets)
            .await
    }

    async fn decode_with_offsets(
        &self,
        device: &mut Device,
        latents: &Tensor<device::Dram>,
        offsets: &HbmTensor<i32, Chips, m![LiveValues]>,
    ) -> Result<HbmTensor<f32, Chips, m![Stereo, LiveSamples]>, Error> {
        let input = pack_latents(device, latents, offsets).await?;
        let mut waveform = audio::Output::<Chips>::alloc(device)?;
        let model = borrow::<audio::Decoder>(&self.model);
        launch(forward, (&mut *device, &&model, &input))
            .output(&mut waveform)
            .await?;
        trim_waveform(device, &waveform)
    }

    /// Downloads the decoder's weights into host memory.
    pub(super) fn to_host(
        &self,
        device: &mut Device,
    ) -> Result<audio::Decoder<Chips, Host>, Error> {
        download::<audio::Decoder>(&self.model, device)
    }

    pub(super) fn replace(
        &self,
        delta: &audio::Decoder<Chips, Delta>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Ok(Self {
            model: replace::<audio::Decoder>(&self.model, delta, device)?,
            pack_offsets: Arc::clone(&self.pack_offsets),
            packed_offsets: Arc::clone(&self.packed_offsets),
            latent_std: Arc::clone(&self.latent_std),
            latent_mean: Arc::clone(&self.latent_mean),
        })
    }

    pub(super) fn overwrite(
        &mut self,
        delta: &audio::Decoder<Chips, Delta>,
        device: &mut Device,
    ) -> Result<(), Error> {
        overwrite::<audio::Decoder>(&mut self.model, delta, device)
    }

    /// Bytes a chip gives up for one call, or for the waveform it returns if that takes more.
    pub(super) fn workspace_bytes(device: &Device) -> usize {
        let workspace = [
            audio::Input::<Chips>::size(),
            audio::Output::<Chips>::size(),
            LiveValues::SIZE * size_of::<f32>(),
            LiveValues::SIZE * size_of::<i32>(),
            LiveValues::SIZE * size_of::<i32>(),
        ];
        let output = Chips::SIZE * OUTPUT_SHAPE.into_iter().product::<usize>() * size_of::<f32>();
        occupied(device, workspace).max(occupied(device, [output]))
    }
}

/// Build byte offsets in decoder row order from the channel-major latent input.
fn latent_pack_offsets() -> Vec<i32> {
    let mut offsets = Vec::with_capacity(LiveValues::SIZE);
    for stereo in 0..Stereo::SIZE {
        for time in 0..audio::Latent::SAMPLES {
            for channel in 0..Channels::SIZE {
                let element = (stereo * Channels::SIZE + channel) * audio::Latent::SAMPLES + time;
                offsets.push((element * size_of::<f32>()) as i32);
            }
        }
    }
    offsets
}

/// Gather transposed live scalar values and place them into zero-padded `[2,208,32]` HBM rows.
async fn pack_latents(
    device: &mut Device,
    latents: &Tensor<device::Dram>,
    offsets: &HbmTensor<i32, Chips, m![LiveValues]>,
) -> Result<audio::Input<Chips>, Error> {
    let source: HbmTensor<f32, Chips, m![LatentValues, ScalarAxis]> =
        crate::tensor::alias(latents.buffer(), ..).map_err(Error::from)?;
    let live = launch(gather_audio_latents, (&mut *device, &source, offsets)).await?;
    let mut output: HbmTensor<f32, Chips, m![PackedValues, ScalarAxis]> =
        super::zeros::<f32, m![PackedValues, ScalarAxis]>(device).await?;
    {
        let live: HbmTensorView<'_, f32, Chips, m![LiveValues, ScalarAxis]> =
            unsafe { live.view().reshape() };
        let destination: HbmTensorViewMut<'_, f32, Chips, m![PackedValues, ScalarAxis]> =
            unsafe { output.view_mut().reshape() };
        live.tile::<m![LiveValues], { LivePerChannel::SIZE }, m![
            LiveValues = { LivePerChannel::SIZE } # LiveValues,
            ScalarAxis
        ]>(0)
            .to_hbm_view(
                &mut device.tdma,
                destination.tile::<m![PackedValues], { LivePerChannel::SIZE }, m![
                    PackedValues = { LivePerChannel::SIZE } # PackedValues,
                    ScalarAxis
                ]>(0),
            );
        let destination: HbmTensorViewMut<'_, f32, Chips, m![PackedValues, ScalarAxis]> =
            unsafe { output.view_mut().reshape() };
        live.tile::<m![LiveValues], { LivePerChannel::SIZE }, m![
            LiveValues = { LivePerChannel::SIZE } # LiveValues,
            ScalarAxis
        ]>(LivePerChannel::SIZE)
            .to_hbm_view(
                &mut device.tdma,
                destination.tile::<m![PackedValues], { LivePerChannel::SIZE }, m![
                    PackedValues = { LivePerChannel::SIZE } # PackedValues,
                    ScalarAxis
                ]>(PackedPerChannel::SIZE),
            );
    }
    Ok(unsafe { output.reshape() })
}

/// Copy each channel's live samples, dropping the decoder's 800-sample suffix on HBM.
fn trim_waveform(
    device: &mut Device,
    waveform: &audio::Output<Chips>,
) -> Result<HbmTensor<f32, Chips, m![Stereo, LiveSamples]>, Error> {
    let source: HbmTensorView<'_, f32, Chips, m![Stereo, AudioSamples]> =
        unsafe { waveform.view().reshape() };
    let mut output: HbmTensor<f32, Chips, m![Stereo, LiveSamples]> = HbmTensor::alloc(device)?;
    for channel in 0..Stereo::SIZE {
        let source: HbmTensorView<'_, f32, Chips, m![Stereo = 1 # Stereo, AudioSamples]> =
            source.tile::<m![Stereo], 1, m![Stereo = 1 # Stereo, AudioSamples]>(channel);
        let destination: HbmTensorViewMut<'_, f32, Chips, m![Stereo = 1 # Stereo, LiveSamples]> =
            output
                .view_mut()
                .tile::<m![Stereo], 1, m![Stereo = 1 # Stereo, LiveSamples]>(channel);
        source
            .tile::<m![AudioSamples], { LiveSamples::SIZE }, m![
                Stereo = 1 # Stereo,
                AudioSamples = { LiveSamples::SIZE } # AudioSamples
            ]>(0)
            .to_hbm_view(
                &mut device.tdma,
                destination.tile::<m![LiveSamples], { LiveSamples::SIZE }, m![
                    Stereo = 1 # Stereo,
                    LiveSamples = { LiveSamples::SIZE } # LiveSamples
                ]>(0),
            );
    }
    Ok(output)
}

/// Start rows for the live prefix of each channel in the padded decoder output and result.
#[cfg(test)]
fn waveform_channel_starts(channel: usize) -> (usize, usize) {
    (channel * audio::Samples::SIZE, channel * LiveSamples::SIZE)
}

/// Checked architecture-layout values. Keeping construction separate from packing prevents a
/// correctly sized payload with a different declared layout from reaching the compiled entry.
#[cfg(test)]
pub(super) struct Latents {
    values: Vec<f32>,
}

#[cfg(test)]
impl Latents {
    pub(super) fn new(latents: &Tensor<host::Dram>) -> Result<Self, Error> {
        if latents.dtype() != Dtype::F32 || latents.shape() != INPUT_SHAPE {
            return Err(Error::InvalidInput(
                "audio decode requires contiguous float32 [2,32,207]".into(),
            ));
        }
        Ok(Self {
            values: bytemuck::pod_collect_to_vec(latents.bytes()?),
        })
    }

    fn pack(self) -> HostTensor<f32, m![Stereo, { Symbol<audio::Latent> }, Channels]> {
        let mut rows = vec![0.0_f32; Stereo::SIZE * audio::Latent::SIZE * Channels::SIZE];
        for batch in 0..Stereo::SIZE {
            for time in 0..audio::Latent::SAMPLES {
                for channel in 0..Channels::SIZE {
                    let source = (batch * Channels::SIZE + channel) * audio::Latent::SAMPLES + time;
                    let destination =
                        (batch * audio::Latent::SIZE + time) * Channels::SIZE + channel;
                    rows[destination] = self.values[source];
                }
            }
        }
        HostTensor::from_vec(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::config::minimax_h3::Statistics;

    /// The wrapper's 32 per-channel statistics repeat over stereo and time in packed row order.
    #[test]
    fn expands_latent_statistics_in_stereo_time_channel_order() {
        let statistics = Statistics {
            mean: std::array::from_fn(|channel| channel as f64 + 0.25),
            std: std::array::from_fn(|channel| channel as f64 + 1.5),
        };
        let (std, mean) = latent_statistics(&statistics);
        for stereo in 0..Stereo::SIZE {
            for time in 0..audio::Latent::SAMPLES {
                for channel in 0..Channels::SIZE {
                    let index = (stereo * audio::Latent::SAMPLES + time) * Channels::SIZE + channel;
                    assert_eq!(std[index], (channel as f64 + 1.5) as f32);
                    assert_eq!(mean[index], (channel as f64 + 0.25) as f32);
                }
            }
        }
    }

    /// Channel-major latents pack time-major with a zeroed last row; other layouts are refused.
    #[test]
    fn preserves_audio_latents() {
        let values: Vec<f32> = (0..INPUT_SHAPE.into_iter().product::<usize>())
            .map(|index| index as f32)
            .collect();
        let latents = |bytes: Vec<u8>, shape: [usize; 3], dtype: Dtype| {
            let latents = Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), dtype)
                .and_then(|latents| latents.to_host())
                .unwrap();
            Latents::new(&latents)
        };
        let rows = latents(f32::to_buf(&values), INPUT_SHAPE, Dtype::F32)
            .unwrap()
            .pack()
            .into_vec();
        assert_eq!(
            [0, 1, 32, 6624, 6656, 6657].map(|index| rows[index]),
            [0., 207., 1., 0., 6624., 6831.]
        );
        let offsets = latent_pack_offsets();
        assert_eq!(offsets.len(), LiveValues::SIZE);
        assert_eq!(
            [0, 1, 31, 32, 6623, 6624, 6625, 13247].map(|index| offsets[index]),
            [
                0,
                207 * 4,
                31 * 207 * 4,
                4,
                6623 * 4,
                6624 * 4,
                6831 * 4,
                13247 * 4
            ]
        );
        for (shape, dtype) in [
            ([2, 32, 208], Dtype::F32),
            ([2, 207, 32], Dtype::F32),
            (INPUT_SHAPE, Dtype::Bf16),
        ] {
            let bytes = vec![0; shape.into_iter().product::<usize>() * dtype.size()];
            assert!(matches!(
                latents(bytes, shape, dtype),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    /// The production HBM gather maps every time-major decoder lane to channel-major input.
    #[test]
    fn production_gather_offsets_match_audio_coordinates() {
        let offsets = latent_pack_offsets();
        assert_eq!(
            offsets.len(),
            Stereo::SIZE * audio::Latent::SAMPLES * Channels::SIZE
        );
        for stereo in 0..Stereo::SIZE {
            for time in 0..audio::Latent::SAMPLES {
                for channel in 0..Channels::SIZE {
                    let destination =
                        (stereo * audio::Latent::SAMPLES + time) * Channels::SIZE + channel;
                    let source =
                        (stereo * Channels::SIZE + channel) * audio::Latent::SAMPLES + time;
                    assert_eq!(
                        offsets[destination],
                        i32::try_from(source * size_of::<f32>()).unwrap(),
                        "stereo {stereo}, time {time}, channel {channel}"
                    );
                }
            }
        }
        // `pack_latents` copies only 207 live rows per stereo channel into 208-row storage;
        // its zero initialization therefore leaves exactly the two final rows as padding.
        let live_rows = LivePerChannel::SIZE / Channels::SIZE;
        let packed_rows = PackedPerChannel::SIZE / Channels::SIZE;
        assert_eq!([live_rows, packed_rows], [207, 208]);
        assert_eq!(live_rows, audio::Latent::SAMPLES);
        assert_eq!(packed_rows, audio::Latent::SIZE);
    }

    /// Production HBM gathering preserves channel/time coordinates and zeroes both padding rows.
    #[tokio::test(flavor = "current_thread")]
    async fn production_pack_latents_matches_audio_coordinate_oracle() {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let values: Vec<f32> = (0..LatentValues::SIZE)
            .map(|index| {
                let time = index % audio::Latent::SAMPLES;
                let channel = index / audio::Latent::SAMPLES % Channels::SIZE;
                let stereo = index / (audio::Latent::SAMPLES * Channels::SIZE);
                (stereo * 100_000 + channel * 1_000 + time) as f32
            })
            .collect();
        let input = replicate(HostTensor::<f32, m![LatentValues, ScalarAxis]>::from_vec(
            values,
        ));
        let input: HbmTensor<f32, Chips, m![LatentValues, ScalarAxis]> =
            input.to_hbm(&mut device.pdma).await.unwrap();
        let input = Tensor::<device::Dram>::new(
            &device,
            input.into_buffer(),
            INPUT_SHAPE.to_vec(),
            Dtype::F32,
        )
        .unwrap();
        let offsets = replicate(HostTensor::<i32, m![LiveValues]>::from_vec(
            latent_pack_offsets(),
        ))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

        let packed = pack_latents(&mut device, &input, &offsets).await.unwrap();
        let actual = packed
            .to_host::<m![{ Chips }, Stereo, { Symbol<audio::Latent> }, Channels]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert_eq!(
            actual.len(),
            Chips::SIZE * Stereo::SIZE * audio::Latent::SIZE * Channels::SIZE
        );
        for chip in 0..Chips::SIZE {
            for stereo in 0..Stereo::SIZE {
                for time in 0..audio::Latent::SIZE {
                    for channel in 0..Channels::SIZE {
                        let at = ((chip * Stereo::SIZE + stereo) * audio::Latent::SIZE + time)
                            * Channels::SIZE
                            + channel;
                        let expected = if time < audio::Latent::SAMPLES {
                            (stereo * 100_000 + channel * 1_000 + time) as f32
                        } else {
                            0.0
                        };
                        assert_eq!(
                            actual[at], expected,
                            "chip {chip}, stereo {stereo}, time {time}, channel {channel}"
                        );
                    }
                }
            }
        }
    }

    /// HBM trimming keeps each channel's first 82,800 samples and drops its padded suffix.
    #[test]
    fn production_waveform_ranges_match_channel_coordinates() {
        for channel in 0..Stereo::SIZE {
            let (source_start, output_start) = waveform_channel_starts(channel);
            assert_eq!(source_start, channel * audio::Samples::SIZE);
            assert_eq!(output_start, channel * LiveSamples::SIZE);
            for sample in [0, 1, LiveSamples::SIZE - 1] {
                let source = source_start + sample;
                let output = output_start + sample;
                assert_eq!(source, channel * audio::Samples::SIZE + sample);
                assert_eq!(output, channel * LiveSamples::SIZE + sample);
            }
            assert_eq!(
                source_start + LiveSamples::SIZE,
                channel * audio::Samples::SIZE + LiveSamples::SIZE
            );
        }
    }

    /// The production HBM trim copies each channel's live prefix and drops its padded tail.
    #[tokio::test(flavor = "current_thread")]
    async fn production_trim_waveform_matches_channel_oracle() {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let values: Vec<f32> = (0..Stereo::SIZE)
            .flat_map(|channel| {
                (0..audio::Samples::SIZE).map(move |sample| {
                    if sample < LiveSamples::SIZE {
                        (channel * 1_000_000 + sample) as f32
                    } else {
                        (8_000_000 + channel * audio::Samples::SIZE + sample) as f32
                    }
                })
            })
            .collect();
        let host =
            replicate(HostTensor::<f32, m![Stereo, { Symbol<audio::Samples> }]>::from_vec(values));
        let waveform: HbmTensor<f32, Chips, m![Stereo, { Symbol<audio::Samples> }]> =
            host.to_hbm(&mut device.pdma).await.unwrap();

        let trimmed = trim_waveform(&mut device, &waveform).unwrap();
        let actual = trimmed
            .to_host::<m![{ Chips }, Stereo, LiveSamples]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert_eq!(actual.len(), Chips::SIZE * Stereo::SIZE * LiveSamples::SIZE);
        for chip in 0..Chips::SIZE {
            for channel in 0..Stereo::SIZE {
                for sample in 0..LiveSamples::SIZE {
                    let at = (chip * Stereo::SIZE + channel) * LiveSamples::SIZE + sample;
                    assert_eq!(
                        actual[at],
                        (channel * 1_000_000 + sample) as f32,
                        "chip {chip}, channel {channel}, sample {sample}"
                    );
                }
            }
        }
    }
}
