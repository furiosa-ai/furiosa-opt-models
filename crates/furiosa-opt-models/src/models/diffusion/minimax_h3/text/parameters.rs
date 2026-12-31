//! Bind the checked pipeline documents to the public encoder tree without a second tensor owner.

use super::{DEFAULT_MAX_TEXT, P, text};
use crate::Error;
use crate::checkpoint::config::minimax_h3::Inputs;
use crate::checkpoint::transfer::{replace_host, share_host, stage};
use crate::checkpoint::{Host, Load, Loader, Storage};

pub(crate) type Delta = text::Body<P, crate::checkpoint::Delta>;

pub(crate) struct Parameters(pub(super) text::Body<P, Host>);

/// What the language model names the output projection of its attention.
const NAMES: &[(&str, &str)] = &[("output", "o_proj")];

/// Shares every host leaf.
impl Clone for Parameters {
    fn clone(&self) -> Self {
        Self(share_host::<text::Body<P>>(&self.0))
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

impl Parameters {
    pub(crate) fn replace(&self, delta: &Delta) -> Result<Self, Error> {
        replace_host::<text::Body<P>>(&self.0, delta).map(Self)
    }

    /// Parses a partial weight update without requiring config documents.
    pub(crate) fn load_delta(loader: &mut Loader<'_>, inputs: &Inputs) -> Result<Delta, Error> {
        let config = inputs.text_encoder;
        let component = &inputs.layout.text_encoder;
        loader.field("text_encoder", &component.prefix, |l| {
            l.strict(|l| {
                ignore_unused(l, config.layers);
                l.family(NAMES, |l| {
                    l.field("body", "model.language_model", Delta::load)
                })
            })
        })
    }

    /// Called at the pipeline root. The component scope remains strict even when used alone;
    /// in a full traversal its exact exclusions participate in the parent's strict accounting.
    pub(crate) fn load(loader: &mut Loader<'_>, inputs: &Inputs) -> Result<Self, Error> {
        let config = inputs.text_encoder;
        if (config.positions).is_some_and(|positions| positions.get() < DEFAULT_MAX_TEXT) {
            return Err(Error::Unsupported {
                name: "text_encoder.capacity".into(),
                reason: format!("the checkpoint's position limit is below {DEFAULT_MAX_TEXT}"),
            });
        }
        let component = &inputs.layout.text_encoder;
        let staged = loader.configured(&component.config_name(), |l| {
            // The checked text schema accepts the nested and the flat form.
            let nested = l.source().config().get("text_config").is_some();
            l.config(if nested { "text_config" } else { "" }, |l| {
                l.field("text_encoder", &component.prefix, |l| {
                    l.strict(|l| {
                        ignore_unused(l, config.layers);
                        l.family(NAMES, |l| {
                            l.field(
                                "body",
                                "model.language_model",
                                text::Body::<P, Storage>::load,
                            )
                        })
                    })
                })
            })
        })?;
        stage::<text::Body<P>>(&staged).map(Self)
    }
}
