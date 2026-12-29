//! Bind the checked pipeline documents to the public encoder tree without a second tensor owner.

use super::{DEFAULT_MAX_TEXT, P, text};
use crate::Error;
use crate::checkpoint::config::kinds::minimax_h3::Inputs;
use crate::checkpoint::{Load, Loader, clone_host, replace_host, to_host};
use crate::tensor::{Lazy, Staged};

pub(crate) type Delta = text::Body<P, crate::tensor::Delta>;

pub(crate) struct Weights(pub(super) text::Body<P, Staged>);

/// Shares every host leaf.
impl Clone for Weights {
    fn clone(&self) -> Self {
        Self(clone_host::<text::Body<P>>(&self.0))
    }
}

fn ignore_unused(loader: &mut Loader<'_>, checkpoint_layers: usize) {
    for prefix in [
        "model.visual",
        "visual",
        "lm_head",
        "model.language_model.norm",
    ] {
        loader.ignore(prefix);
    }
    for at in text::LAYERS..checkpoint_layers {
        loader.ignore(&format!("model.language_model.layers.{at}"));
    }
}

impl Weights {
    pub(crate) fn replace(&self, delta: &Delta) -> Result<Self, Error> {
        replace_host::<text::Body<P>>(&self.0, delta).map(Self)
    }

    /// Parses a partial weight update without requiring config documents.
    pub(crate) fn load_delta(loader: &mut Loader<'_>, inputs: &Inputs) -> Result<Delta, Error> {
        let config = inputs.text_encoder();
        let component = inputs.layout().text_encoder();
        loader.field("text_encoder", component.tensor_prefix(), |l| {
            l.strict(|l| {
                ignore_unused(l, config.checkpoint_layers());
                l.field("body", "model.language_model", Delta::load)
            })
        })
    }

    /// Called at the pipeline root. The component scope remains strict even when used alone;
    /// in a full traversal its exact exclusions participate in the parent's strict accounting.
    pub(crate) fn load(loader: &mut Loader<'_>, inputs: &Inputs) -> Result<Self, Error> {
        let config = inputs.text_encoder();
        if (config.positions()).is_some_and(|positions| positions.get() < DEFAULT_MAX_TEXT) {
            return Err(Error::Unsupported {
                name: "text_encoder.capacity".into(),
                reason: format!("the checkpoint's position limit is below {DEFAULT_MAX_TEXT}"),
            });
        }
        let component = inputs.layout().text_encoder();
        let staged = loader.configured(&component.config_name(), |l| {
            // The checked text schema accepts the nested and the flat form.
            let nested = l.source().config().get("text_config").is_some();
            l.config(if nested { "text_config" } else { "" }, |l| {
                l.field("text_encoder", component.tensor_prefix(), |l| {
                    l.strict(|l| {
                        ignore_unused(l, config.checkpoint_layers());
                        l.field("body", "model.language_model", text::Body::<P, Lazy>::load)
                    })
                })
            })
        })?;
        to_host::<text::Body<P>>(&staged).map(Self)
    }
}
