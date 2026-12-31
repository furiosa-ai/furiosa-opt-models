//! The language model's fields of a config that nests them beside another tower's.

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::Refusal;
use serde_json::Value;
use std::borrow::Cow;

/// The language model's fields: a nested `text_config`, which takes the whole model's quantization
/// and tying where it names none, else the document.
pub(crate) fn language(document: &Value) -> Result<Cow<'_, Value>, Refusal> {
    let mut text = match document.get("text_config") {
        None | Some(Value::Null) => return Ok(Cow::Borrowed(document)),
        Some(Value::Object(text)) => text.clone(),
        Some(other) => {
            return Err(Refusal::Invalid(format!(
                "text_config: expected an object, found {other}"
            )));
        }
    };
    for field in ["quantization_config", "tie_word_embeddings"] {
        let outer = document.get(field).filter(|value| !value.is_null());
        let inner = text.get(field).filter(|value| !value.is_null());
        if let (Some(outer), None) = (outer, inner) {
            text.insert(field.to_owned(), outer.clone());
        }
    }
    Ok(Cow::Owned(Value::Object(text)))
}

impl Checkpoint {
    /// This checkpoint with its [`language`] fields as its config: untied where a nested one declares no
    /// tying, as its class defaults.
    pub(crate) fn unnest_language(mut self) -> Result<Self, Error> {
        const NAME: &str = "config.json";
        let Some(config) = self.configs.get_mut(NAME) else {
            return Ok(self);
        };
        let text = match language(config).map_err(|refusal| refusal.at(NAME))? {
            Cow::Borrowed(_) => return Ok(self),
            Cow::Owned(mut text) => {
                if let Some(fields) = text.as_object_mut() {
                    fields.entry("tie_word_embeddings").or_insert(false.into());
                }
                text
            }
        };
        *config = text;
        Ok(self)
    }
}
