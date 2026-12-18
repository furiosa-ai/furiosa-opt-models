//! Build serving test engines through the shared NPU reservation queue.

/// Open configured devices through the same reservation queue as other NPU tests.
pub(crate) async fn build(
    config: furiosa_opt_serve::ServeConfig,
) -> Result<furiosa_opt_serve::ServeEngine, furiosa_opt_serve::ServeError> {
    use furiosa_opt_serve::ModelExecution;
    use furiosa_opt_std::prelude::Placement;

    let placements = config
        .models
        .iter()
        .flat_map(|model| {
            let chips = model
                .chips
                .iter()
                .map(|chip| u8::try_from(*chip).expect("configured chip IDs fit in u8"))
                .collect::<Vec<_>>();
            if model.execution == ModelExecution::Pipeline {
                vec![Placement { chips, pes: 0..8 }]
            } else {
                chips
                    .into_iter()
                    .map(|chip| Placement {
                        chips: vec![chip],
                        pes: 0..8,
                    })
                    .collect()
            }
        })
        .collect::<Vec<_>>();
    let devices = tokio::task::spawn_blocking(move || {
        placements
            .into_iter()
            .map(furiosa_opt_models::tests::open)
            .collect()
    })
    .await
    .expect("the shared device reservation queue completes");
    furiosa_opt_serve::ServeEngine::builder(config)
        .with_devices(devices)
        .build()
        .await
}
