//! Host-staged weight trees for H3's denoiser, media decoders, and text encoder.
//!
//! The joint blocks stay mapped: each is packed and uploaded on its own, so no host image of all
//! of them exists. The first one is also staged as a tree, for TeaCache's probe.

use super::joint;
use crate::Hbm;
use crate::checkpoint::{Checkpoint, Children, Load, LoadError, Loader, to_host};
use crate::config::minimax_h3::Inputs;
use crate::tensor::{Host, Storage};
use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::{self, DEPTH, Model};
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::{self, Chips};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio, transformer, video};

/// The denoiser's stages around the joint blocks, and the first block for TeaCache's probe.
pub(super) type Denoiser<X = Hbm> = Model<
    denoiser::Embeddings<X>,
    transformer::Refiner<embeddings::Width, transformer::Attended, transformer::Expanded, X>,
    denoiser::Block<X>,
    denoiser::Heads<X>,
>;

/// One strict traversal prepares all pipeline weights in host memory without opening a device.
pub(super) struct Prepared {
    pub(super) inputs: Inputs,
    pub(super) denoiser: Denoiser<Host>,
    pub(super) joint: Vec<joint::Source>,
    pub(super) video: video::Decoder<Chips, Host>,
    pub(super) audio: audio::Decoder<Chips, Host>,
    pub(super) text: super::text::Weights,
}

impl Prepared {
    /// Reuses checked documents from the open boundary; no second sidecar read.
    pub(super) fn load_with_inputs(
        source: &Checkpoint,
        capacity: usize,
        inputs: Inputs,
    ) -> Result<Self, LoadError> {
        Loader::new(source).strict(|loader| {
            // Check text capacity first so invalid capacities fail before reading larger trees.
            let text = super::text::Weights::load(loader, &inputs, capacity)?;
            let layout = inputs.layout();
            let mut children = Children::default();
            let denoiser = children.ask(loader.field(
                "denoiser",
                layout.transformer().tensor_prefix(),
                |l| {
                    // Rotations come from rope_theta; ignore the stored inverse-frequency buffer.
                    l.ignore("rope.inv_freq");
                    denoiser::Denoiser::<Storage>::load(l)
                },
            ))?;
            let video =
                children.ask(
                    loader.field("video", layout.video_vae().tensor_prefix(), |l| {
                        l.strict(|l| {
                            l.ignore("encoder");
                            l.ignore("quant_conv");
                            l.ignore("decoder.mask_token");
                            video::Decoder::<Chips, Storage>::load(l)
                        })
                    }),
                )?;
            let audio =
                children.ask(
                    loader.field("audio", layout.audio_vae().tensor_prefix(), |l| {
                        l.strict(|l| {
                            for prefix in ["encoder", "pre_block", "logs_proj", "mean_proj"] {
                                l.ignore(prefix);
                            }
                            audio::Decoder::<Chips, Storage>::load(l)
                        })
                    }),
                )?;
            let ((denoiser, video), audio) = children.node(denoiser.zip(video).zip(audio))?;
            let [first, ..] = denoiser.blocks.layers;
            let denoiser = to_host::<Denoiser>(&Model {
                embeddings: denoiser.embeddings,
                refiner: denoiser.refiner,
                blocks: first,
                heads: denoiser.heads,
            })?;
            let joint = (0..DEPTH)
                .map(|block| {
                    joint::Source::new(source, layout.transformer().tensor_prefix(), block)
                })
                .collect::<Result<_, _>>()?;
            let video = to_host::<video::Decoder>(&video)?;
            let audio = to_host::<audio::Decoder>(&audio)?;
            Ok(Self {
                inputs,
                denoiser,
                joint,
                video,
                audio,
                text,
            })
        })
    }
}
