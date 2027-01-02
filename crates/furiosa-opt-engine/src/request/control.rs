//! Model memory and adapter operations offered by the repository's native plugins.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyTag {
    Weights,
    KvCache,
}

/// How much host-side checkpoint state to retain while model weights sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "u8", into = "u8")]
pub enum SleepLevel {
    /// Retain staged host weights so wake can restore without rereading the checkpoint.
    #[default]
    KeepHostWeights,
    /// Drop staged host weights so wake rereads the checkpoint.
    DropHostWeights,
}

impl TryFrom<u8> for SleepLevel {
    type Error = &'static str;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::KeepHostWeights),
            2 => Ok(Self::DropHostWeights),
            _ => Err("sleep level must be 1 or 2"),
        }
    }
}

impl From<SleepLevel> for u8 {
    fn from(value: SleepLevel) -> Self {
        match value {
            SleepLevel::KeepHostWeights => 1,
            SleepLevel::DropHostWeights => 2,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelControl {
    Status,
    Sleep {
        #[serde(default)]
        level: SleepLevel,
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
fn yes() -> bool {
    true
}
impl ModelControl {
    pub(crate) fn mutates(&self) -> bool {
        !matches!(self, Self::Status | Self::ListAdapters)
    }
}

#[cfg(test)]
mod tests {
    use super::{ModelControl, SleepLevel};

    #[test]
    fn sleep_level_keeps_the_numeric_http_contract_and_rejects_unknown_values() {
        let control: ModelControl = serde_json::from_value(serde_json::json!({
            "operation": "sleep", "level": 2
        }))
        .unwrap();
        assert!(matches!(
            control,
            ModelControl::Sleep {
                level: SleepLevel::DropHostWeights,
                ..
            }
        ));
        assert_eq!(
            serde_json::to_value(control).unwrap()["level"],
            serde_json::json!(2)
        );
        assert!(
            serde_json::from_value::<ModelControl>(serde_json::json!({
                "operation": "sleep", "level": 3
            }))
            .is_err()
        );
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
