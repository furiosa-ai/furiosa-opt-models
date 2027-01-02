//! Where the components of a pipeline's checkpoint lie.
//!
//! The index names each component's class, and may give it another folder; the config of a wrapper may
//! place its parameters one folder below.

use super::Checkpoint;
use crate::Error;
use serde_json::Value;
use std::path::{self, Path};

/// The document that makes a folder a pipeline's and declares its components.
pub(crate) const INDEX: &str = "model_index.json";

/// A component's folder and tensor prefix in the checkpoint, both from the checkpoint root and with
/// the wrapper's `source_path`, if any, under the folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Component {
    /// The folder of the wrapper's documents.
    folder: String,
    /// The folder of the parameters and the documents beside them.
    stored: String,
    /// The prefix of the parameters' names.
    pub(crate) prefix: String,
}

impl Component {
    /// The document that configures the wrapper.
    pub(crate) fn config_name(&self) -> String {
        format!("{}/config.json", self.folder)
    }

    /// The document `name` beside the parameters.
    pub(crate) fn stored_name(&self, name: &str) -> String {
        format!("{}/{name}", self.stored)
    }

    /// Where the index of `source` places the component `name`, refused unless it is of `class`.
    pub(crate) fn read(source: &Checkpoint, name: &str, class: &str) -> Result<Self, Error> {
        let invalid = |name: &str, reason: &str| Error::InvalidData {
            name: name.into(),
            reason: reason.into(),
        };
        let key = format!("{INDEX}:{name}");
        let value = source
            .object(INDEX)?
            .get(name)
            .filter(|v| !v.is_null())
            .ok_or_else(|| Error::Missing(vec![key.clone()]))?;
        let array = value
            .as_array()
            .ok_or_else(|| invalid(&key, "expected a component declaration array"))?;
        if array.iter().all(Value::is_null) {
            return Err(Error::Missing(vec![key]));
        }
        let folder = match array.as_slice() {
            [Value::String(_), Value::String(found)] if found == class => name,
            [Value::String(_), Value::String(found), Value::Object(spec)] if found == class => spec
                .get("subfolder")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid(&key, "modular component requires a string subfolder"))?,
            [Value::String(_), Value::String(found), ..] if found != class => {
                return Err(invalid(&key, &format!("expected {class}, found {found}")));
            }
            _ => {
                return Err(invalid(
                    &key,
                    "expected [library, class] or [library, class, {subfolder}]",
                ));
            }
        };
        Self::single_entry(folder, &key)?;
        let config_name = format!("{folder}/config.json");
        let subfolder = source
            .object(&config_name)?
            .get("source_path")
            .map(|value| {
                let name = format!("{config_name}:source_path");
                let entry = value
                    .as_str()
                    .ok_or_else(|| invalid(&name, "expected one filename"))?;
                Self::single_entry(entry, &name)?;
                Ok::<_, Error>(entry)
            })
            .transpose()?;
        let nested = |separator: &str| {
            subfolder.map_or_else(
                || folder.to_owned(),
                |subfolder| format!("{folder}{separator}{subfolder}"),
            )
        };
        Ok(Self {
            folder: folder.to_owned(),
            stored: nested("/"),
            prefix: nested("."),
        })
    }

    /// Refuses the `entry` that `name` gives unless it is the name of one file or folder.
    fn single_entry(entry: &str, name: &str) -> Result<(), Error> {
        let mut components = Path::new(entry).components();
        if !matches!(components.next(), Some(path::Component::Normal(_)))
            || components.next().is_some()
            || Path::new(entry)
                .file_name()
                .is_none_or(|file| file != entry)
        {
            return Err(Error::InvalidData {
                name: name.into(),
                reason: "expected one normal filename, without parent, absolute or nested paths"
                    .into(),
            });
        }
        Ok(())
    }
}
