//! Route model management to the lifecycle-serialized executor controller.
use super::Engine;
use crate::{
    EngineError,
    lifecycle::{check_lifecycle, wait_with_lifecycle},
    request::{ModelControl, ModelControlResponse, ServiceRequest, ServiceResponse},
};
use futures_util::FutureExt;
use tokio_util::sync::CancellationToken;
impl Engine {
    pub async fn control(
        &self,
        request: ServiceRequest<ModelControl>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<ModelControlResponse>, EngineError> {
        self.check_admission()?;
        self.control_inner(request, cancel).await
    }

    async fn control_inner(
        &self,
        request: ServiceRequest<ModelControl>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<ModelControlResponse>, EngineError> {
        let (alias, metadata, operation) = request.into_parts();
        let context = metadata.into_context();
        check_lifecycle(&cancel, context.deadline())?;
        let controller = self
            .executors(alias.as_str())?
            .controller()
            .ok_or_else(|| {
                EngineError::Unsupported(
                    "model management is available for native decoder roots only".into(),
                )
            })?;
        let response = std::panic::AssertUnwindSafe(controller.control(operation)).catch_unwind();
        let response = wait_with_lifecycle(response, &cancel, context.deadline()).await?;
        let response = response.map_err(|payload| {
            EngineError::Internal(format!(
                "model control operation panicked: {}",
                panic_reason(payload.as_ref())
            ))
        })??;
        Ok(ServiceResponse::new(alias, response))
    }
}

fn panic_reason(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}
