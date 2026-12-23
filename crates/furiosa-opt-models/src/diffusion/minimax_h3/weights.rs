//! Retained weights for H3's resident denoiser and media decoders.
//!
//! Loading prepares host cells only. The pipeline places this tree on its existing device;
//! request metadata, decoder call contexts and streamed text weights have separate owners.

use crate::checkpoint::{Checkpoint, Children, Load, LoadError, Loader};
use crate::config::minimax_h3::Inputs;
use crate::residency::{Resident, to_cells, tree::Residency};
use crate::tensor::Storage;
use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::Denoiser;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Chips;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio, video};
use std::sync::Arc;

/// One strict traversal prepares all pipeline weights without opening or placing a device.
/// The text controller consumes its prepared tree once; callable resident views share the owner.
pub(super) struct Prepared {
    pub(super) weights: Arc<Weights>,
    pub(super) text: super::text::Weights,
}

impl Prepared {
    /// Reuse the documents already checked by the load boundary; no second sidecar read.
    pub(super) fn load_with_inputs(
        source: &Checkpoint,
        capacity: usize,
        inputs: Inputs,
    ) -> Result<Self, LoadError> {
        Loader::new(source).strict(|loader| {
            // The text loader checks the capacity before preparing any weights. Keep this
            // ahead of the much larger resident tree so invalid capacities fail immediately.
            let text = super::text::Weights::load(loader, &inputs, capacity)?;
            let weights = Arc::new(Weights::load(loader, &inputs)?);
            Ok(Self { weights, text })
        })
    }
}

/// One retained tree and the checked documents used to resolve it. Lengths share these weights.
pub(super) struct Weights {
    inputs: Inputs,
    resident: Resident<Components>,
}

impl Weights {
    /// Load at the checkpoint root using documents already checked by the caller.
    ///
    /// Each physical component is strict when this helper is called alone. For a full pipeline,
    /// call this helper and the text loader inside one outer `Loader::strict` traversal:
    /// that traversal also rejects unclaimed tensors outside these three component prefixes.
    /// Text tensors are neither read nor excluded here. No placement or upload occurs here.
    pub(super) fn load(loader: &mut Loader<'_>, inputs: &Inputs) -> Result<Self, LoadError> {
        let layout = inputs.layout();
        let mut children = Children::default();
        let denoiser =
            children.ask(
                loader.field("denoiser", layout.transformer().tensor_prefix(), |l| {
                    // Request rotations are generated from the checked rope_theta configuration.
                    // This stored inverse-frequency buffer is not a callable weight of the tree.
                    // Account for this exact buffer without hiding any transformer parameters.
                    l.ignore("rope.inv_freq");
                    Denoiser::<Storage>::load(l)
                }),
            )?;
        let video =
            children.ask(
                loader.field("video", layout.video_vae().tensor_prefix(), |l| {
                    l.strict(|l| {
                        // This pipeline decodes only. Keep the public physical prefix,
                        // including source_path, and account for the unused video weights.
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
        let denoiser = to_cells::<Denoiser>(&denoiser)?;
        let video = to_cells::<video::Decoder>(&video)?;
        let audio = to_cells::<audio::Decoder>(&audio)?;
        Ok(Self {
            // Retain sidecar statistics and schedule shifts as metadata. Decoder projections
            // do not apply latent statistics to their weights or input values.
            inputs: inputs.clone(),
            resident: Resident::<Components>::new(Components {
                denoiser,
                video,
                audio,
            }),
        })
    }

    pub(super) fn inputs(&self) -> &Inputs {
        &self.inputs
    }

    /// The whole resident group for placement, admission or retirement through shared residency.
    /// Upload waits and request-buffer cleanup remain the pipeline caller's responsibility.
    pub(super) fn resident(&self) -> &Resident<Components> {
        &self.resident
    }

    pub(super) fn denoiser(self: &Arc<Self>) -> Component<Denoiser> {
        Component {
            owner: Arc::clone(self),
            resident: self
                .resident
                .part::<Denoiser>("denoiser", |tree| &tree.denoiser),
        }
    }

    pub(super) fn video(self: &Arc<Self>) -> Component<video::Decoder> {
        Component {
            owner: Arc::clone(self),
            resident: self
                .resident
                .part::<video::Decoder>("video", |tree| &tree.video),
        }
    }

    pub(super) fn audio(self: &Arc<Self>) -> Component<audio::Decoder> {
        Component {
            owner: Arc::clone(self),
            resident: self
                .resident
                .part::<audio::Decoder>("audio", |tree| &tree.audio),
        }
    }
}

/// Named children of the resident group; only their existing model trees define weight formats.
/// This tree's paths identify residency views, independently of physical checkpoint prefixes.
pub(crate) struct Components<D = Denoiser, V = video::Decoder, A = audio::Decoder> {
    pub(crate) denoiser: D,
    pub(crate) video: V,
    pub(crate) audio: A,
}

/// A callable subtree retaining all resident siblings and the checked inputs, without a reload.
/// A future externally exposed component must additionally retain the complete pipeline owner,
/// including its text controller and shared device context.
pub(super) struct Component<T: Residency> {
    owner: Arc<Weights>,
    resident: Resident<T>,
}

impl<T: Residency> Component<T> {
    pub(super) fn resident(&self) -> &Resident<T> {
        &self.resident
    }
}

impl<T: Residency> Clone for Component<T> {
    fn clone(&self) -> Self {
        Self {
            owner: Arc::clone(&self.owner),
            resident: self.resident.clone(),
        }
    }
}
