//! Finish accepted management even if its HTTP caller cancels.
use super::ServingEngine;
use crate::{
    EngineError,
    lifecycle::{check_lifecycle, wait_with_lifecycle},
    request::{ModelControl, ModelControlResponse, ServiceRequest, ServiceResponse},
};
use tokio_util::sync::CancellationToken;
impl ServingEngine {
    pub async fn control(
        &self,
        request: ServiceRequest<ModelControl>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<ModelControlResponse>, EngineError> {
        let (alias, metadata, operation) = request.into_parts();
        let context = metadata.into_context();
        check_lifecycle(&cancel, context.deadline())?;
        let controller = self
            .executors
            .get(alias.as_str())
            .and_then(|executors| executors.controller())
            .ok_or_else(|| {
                EngineError::Unsupported(
                    "model management is available for native decoder roots only".into(),
                )
            })?;
        let running = tokio::spawn(async move { controller.control(operation).await });
        let response = wait_with_lifecycle(running, &cancel, context.deadline())
            .await?
            .map_err(|error| EngineError::Internal(format!("model control task: {error}")))??;
        Ok(ServiceResponse::new(alias, response))
    }
}
