//! Model memory and adapter operations offered by the repository's native plugins.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyTag {
    Weights,
    KvCache,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelControl {
    Status,
    Sleep {
        #[serde(default = "one")]
        level: u8,
        #[serde(default)]
        tags: Vec<ResidencyTag>,
    },
    Wake {
        #[serde(default)]
        tags: Vec<ResidencyTag>,
    },
    Reload,
    LoadAdapter {
        name: String,
        checkpoint: String,
        #[serde(default)]
        revision: Option<String>,
        #[serde(default)]
        pinned: bool,
        #[serde(default)]
        replace: bool,
    },
    UnloadAdapter {
        name: String,
    },
    PinAdapter {
        name: String,
        #[serde(default = "yes")]
        pinned: bool,
    },
    ListAdapters,
}
fn one() -> u8 {
    1
}
fn yes() -> bool {
    true
}
impl ModelControl {
    pub(crate) fn mutates(&self) -> bool {
        !matches!(self, Self::Status | Self::ListAdapters)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct AdapterInfo {
    pub name: String,
    pub pinned: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct ModelGroupStatus {
    pub group: usize,
    pub ready: bool,
    pub asleep: Vec<ResidencyTag>,
    pub adapters: Vec<AdapterInfo>,
}
#[derive(Clone, Debug, Serialize)]
pub struct ModelControlResponse {
    pub groups: Vec<ModelGroupStatus>,
}
