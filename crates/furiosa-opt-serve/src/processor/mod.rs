//! Model-specific processing of decoded media into model-ready task inputs.

mod gemma4;

use std::collections::HashMap;

use crate::{ProcessingInputLimits, codec::EncodeItem};
use furiosa_opt_engine::{
    CheckpointRevision, CheckpointSnapshot, Engine, EngineError, ProcessedMedia,
    TaskKind,
};
use gemma4::Gemma4Processor;
use tokio_util::sync::CancellationToken;

#[derive(Default)]
pub(crate) struct MediaProcessors {
    gemma4: HashMap<String, Gemma4Processor>,
}

impl MediaProcessors {
    #[cfg(test)]
    pub(crate) fn with_test_gemma4_aliases<'a>(aliases: impl IntoIterator<Item = &'a str>) -> Self {
        let processor = Gemma4Processor::test_default();
        Self {
            gemma4: aliases
                .into_iter()
                .map(|alias| (alias.to_owned(), processor))
                .collect(),
        }
    }

    pub(crate) async fn load(engine: &Engine) -> Result<Self, EngineError> {
        let report = engine.inspect(None)?;
        let mut gemma4 = HashMap::new();
        for model in engine.config().models() {
            let has_encode = report.models.iter().any(|entry| {
                entry.model.alias == model.alias
                    && entry.supported_tasks.contains(&TaskKind::Encode)
            });
            if !has_encode {
                continue;
            }

            let revision = model
                .revision
                .as_deref()
                .map(CheckpointRevision::parse)
                .transpose()?;
            let snapshot = CheckpointSnapshot::resolve(&model.checkpoint, revision)
                .await?
                .with_overrides(&model.hf_overrides);
            let processor_snapshot = snapshot.clone();
            let alias = model.alias.clone();
            let processor =
                tokio::task::spawn_blocking(move || Gemma4Processor::load(&processor_snapshot))
                    .await
                    .map_err(|error| {
                        EngineError::Internal(format!(
                            "load media processor for {alias:?}: {error}"
                        ))
                    })??;
            gemma4.insert(model.alias.clone(), processor);
        }
        Ok(Self { gemma4 })
    }

    pub(crate) async fn process(
        &self,
        alias: &str,
        items: Vec<EncodeItem>,
        limits: &ProcessingInputLimits,
        cancel: CancellationToken,
    ) -> Result<Vec<ProcessedMedia>, EngineError> {
        let processor = self.gemma4.get(alias).copied().ok_or_else(|| {
            EngineError::Unsupported(format!("model {alias:?} has no media input processor"))
        })?;
        processor.process(items, limits, cancel).await
    }
}
