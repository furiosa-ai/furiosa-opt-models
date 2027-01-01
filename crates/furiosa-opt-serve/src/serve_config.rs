//! Text and protocol policy kept outside the token-in/token-out engine.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize, de};
use toml::Value;

use crate::{
    EngineError, ServingEngine, engine::InspectionReport, protocol::ChatToolParser,
    tasks::TaskKind, text::ReasoningParser,
};

use crate::text::RerankPairTemplate;

/// Per-model text and protocol choices used by HTTP adapters.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ServeModelConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_parser: Option<ChatToolParser>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_parser: Option<ReasoningParser>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_pair_template: Option<RerankPairTemplate>,
}

/// Bounds applied while the server converts wire inputs into typed ServingEngine requests.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServeInputLimits {
    pub max_text_bytes: usize,
    pub max_media_bytes: usize,
    pub max_media_pixels: usize,
    pub max_video_frames: usize,
    pub max_video_seconds: u32,
    pub max_audio_seconds: u32,
}

impl Default for ServeInputLimits {
    fn default() -> Self {
        Self {
            max_text_bytes: 16 * 1024 * 1024,
            max_media_bytes: 32 * 1024 * 1024,
            max_media_pixels: 40_000_000,
            max_video_frames: 128,
            max_video_seconds: 120,
            max_audio_seconds: 600,
        }
    }
}

impl ServeInputLimits {
    pub fn validate(&self) -> Result<(), EngineError> {
        if [
            self.max_text_bytes,
            self.max_media_bytes,
            self.max_media_pixels,
            self.max_video_frames,
            self.max_video_seconds as usize,
            self.max_audio_seconds as usize,
        ]
        .contains(&0)
        {
            return Err(EngineError::Config(
                "serve text and media input limits must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Server-side text/protocol policy keyed by ServingEngine model alias, plus wire-input bounds.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ServeConfig {
    models: BTreeMap<String, ServeModelConfig>,
    input_limits: ServeInputLimits,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ServeConfigData {
    #[serde(default)]
    models: BTreeMap<String, ServeModelConfig>,
    #[serde(default)]
    input_limits: ServeInputLimits,
}

impl<'de> Deserialize<'de> for ServeConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let data = ServeConfigData::deserialize(deserializer)?;
        Self::new(data.models)
            .and_then(|config| config.with_input_limits(data.input_limits))
            .map_err(de::Error::custom)
    }
}

impl ServeConfig {
    pub fn new(models: BTreeMap<String, ServeModelConfig>) -> Result<Self, EngineError> {
        if models.keys().any(|alias| alias.trim().is_empty()) {
            return Err(EngineError::Config(
                "serve model aliases must not be empty".into(),
            ));
        }
        Ok(Self {
            models,
            input_limits: ServeInputLimits::default(),
        })
    }

    pub fn with_input_limits(
        mut self,
        input_limits: ServeInputLimits,
    ) -> Result<Self, EngineError> {
        input_limits.validate()?;
        self.input_limits = input_limits;
        Ok(self)
    }

    pub fn input_limits(&self) -> &ServeInputLimits {
        &self.input_limits
    }

    pub fn models(&self) -> &BTreeMap<String, ServeModelConfig> {
        &self.models
    }

    pub(crate) fn model(&self, alias: &str) -> ServeModelConfig {
        self.models.get(alias).cloned().unwrap_or_default()
    }

    /// Remove server-owned model options from the CLI's legacy flat TOML before ServingEngine parsing.
    /// Extract serve-only model settings from a TOML value before parsing `EngineConfig`.
    pub fn take_from_engine_toml(value: &mut Value) -> Result<Self, EngineError> {
        let input_limits = take_input_limits(value)?;
        let Some(models) = value
            .as_table_mut()
            .and_then(|root| root.get_mut("models"))
            .and_then(Value::as_array_mut)
        else {
            return Self::default().with_input_limits(input_limits);
        };

        let mut serve_models = BTreeMap::new();
        for model in models {
            let Some(fields) = model.as_table_mut() else {
                continue;
            };
            let Some(alias) = fields
                .get("alias")
                .and_then(Value::as_str)
                .map(str::to_owned)
            else {
                continue;
            };
            let tool_parser = take_field(fields, "tool_parser")?;
            let reasoning_parser = take_field(fields, "reasoning_parser")?;
            let rerank_pair_template = fields
                .get_mut("task_profile")
                .and_then(Value::as_table_mut)
                .and_then(|profile| profile.remove("pair_template"))
                .map(Value::try_into)
                .transpose()?;
            let config = ServeModelConfig {
                tool_parser,
                reasoning_parser,
                rerank_pair_template,
            };
            if config != ServeModelConfig::default() {
                if serve_models.insert(alias.clone(), config).is_some() {
                    return Err(EngineError::Config(format!(
                        "duplicate serve model alias {alias:?}"
                    )));
                }
            }
        }
        Self::new(serve_models)?.with_input_limits(input_limits)
    }

    pub(crate) fn validate_for(
        &self,
        engine: &ServingEngine,
        report: &InspectionReport,
    ) -> Result<(), EngineError> {
        let configured: HashSet<_> = engine
            .config()
            .models()
            .iter()
            .map(|model| model.alias.as_str())
            .collect();
        for alias in self.models.keys() {
            if !configured.contains(alias.as_str()) {
                return Err(EngineError::Config(format!(
                    "serve settings reference unknown ServingEngine model {alias:?}"
                )));
            }
        }

        for model in engine.config().models() {
            let settings = self.model(&model.alias);
            let supported = report
                .models
                .iter()
                .find(|entry| entry.model.alias == model.alias)
                .map(|entry| entry.supported_tasks.as_slice())
                .unwrap_or_default();
            if (settings.tool_parser.is_some() || settings.reasoning_parser.is_some())
                && !supported.contains(&TaskKind::Generate)
            {
                return Err(EngineError::Config(format!(
                    "serve model {:?} configures text-generation parsing without a generation task",
                    model.alias
                )));
            }
            let reranker = supported.contains(&TaskKind::Rerank);
            if reranker != settings.rerank_pair_template.is_some() {
                return Err(EngineError::Config(format!(
                    "serve model {:?} must configure a rerank pair template exactly when ServingEngine exposes rerank",
                    model.alias
                )));
            }
        }
        Ok(())
    }
}

fn take_input_limits(value: &mut Value) -> Result<ServeInputLimits, EngineError> {
    const FIELDS: &[&str] = &[
        "max_text_bytes",
        "max_media_bytes",
        "max_media_pixels",
        "max_video_frames",
        "max_video_seconds",
        "max_audio_seconds",
    ];
    let mut values = toml::map::Map::new();
    if let Some(input) = value
        .as_table_mut()
        .and_then(|root| root.get_mut("limits"))
        .and_then(Value::as_table_mut)
        .and_then(|limits| limits.get_mut("input"))
        .and_then(Value::as_table_mut)
    {
        for field in FIELDS {
            if let Some(value) = input.remove(*field) {
                values.insert((*field).to_owned(), value);
            }
        }
    }
    if values.is_empty() {
        Ok(ServeInputLimits::default())
    } else {
        Value::Table(values).try_into().map_err(EngineError::from)
    }
}

fn take_field<T: for<'de> Deserialize<'de>>(
    fields: &mut toml::map::Map<String, Value>,
    name: &str,
) -> Result<Option<T>, EngineError> {
    fields
        .remove(name)
        .map(Value::try_into)
        .transpose()
        .map_err(EngineError::from)
}
