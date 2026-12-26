//! Bind the checked pipeline documents to the public encoder tree without a second tensor owner.

use super::{DEFAULT_MAX_TEXT, P, text};
use crate::checkpoint::config::kinds::minimax_h3::Inputs;
use crate::checkpoint::{Load, LoadError, Loader, clone_host, to_host};
use crate::tensor::{Host, Storage};

pub(crate) struct Weights {
    pub(super) body: text::Body<P, Host>,
    pub(super) capacity: usize,
}

/// Shares every host leaf.
impl Clone for Weights {
    fn clone(&self) -> Self {
        Self {
            body: clone_host::<text::Body<P>>(&self.body),
            capacity: self.capacity,
        }
    }
}

impl Weights {
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Called at the pipeline root. The component scope remains strict even when used alone;
    /// in a full traversal its exact exclusions participate in the parent's strict accounting.
    pub(crate) fn load(
        loader: &mut Loader<'_>,
        inputs: &Inputs,
        capacity: usize,
    ) -> Result<Self, LoadError> {
        let config = inputs.text_encoder();
        if !(1..=DEFAULT_MAX_TEXT).contains(&capacity)
            || config
                .positions()
                .is_some_and(|positions| positions.get() < capacity)
        {
            return Err(LoadError::Unsupported {
                name: "text_encoder.capacity".into(),
                reason: "text capacity must be in 1..=2048 and fit the checkpoint's position limit"
                    .into(),
            });
        }
        let component = inputs.layout().text_encoder();
        let directory = component
            .directory()
            .to_str()
            .expect("checked JSON component name");
        // The checked text schema accepts the public merged config's nested and flat forms.
        // Tensor names continue to use the physical prefix, including an optional source_path.
        let key = if loader.source().config()[directory]
            .get("text_config")
            .is_some()
        {
            format!("{directory}.text_config")
        } else {
            directory.to_owned()
        };
        let staged = loader.config(&key, |l| {
            l.field("text_encoder", component.tensor_prefix(), |l| {
                l.strict(|l| {
                    for prefix in [
                        "model.visual",
                        "visual",
                        "lm_head",
                        "model.language_model.norm",
                    ] {
                        l.ignore(prefix);
                    }
                    for at in text::LAYERS..config.checkpoint_layers() {
                        l.ignore(&format!("model.language_model.layers.{at}"));
                    }
                    l.field(
                        "body",
                        "model.language_model",
                        text::Body::<P, Storage>::load,
                    )
                })
            })
        })?;
        let body = to_host::<text::Body<P>>(&staged)?;
        Ok(Self { body, capacity })
    }
}
