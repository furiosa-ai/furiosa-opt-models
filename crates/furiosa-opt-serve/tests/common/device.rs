//! Lease visible NPU devices and build serving test engines with their actual placements.

use std::collections::HashSet;

use furiosa_opt_serve::{ModelExecution, ServeError, ServingEngine, ServingEngineConfig};
use furiosa_opt_std::prelude::Topology;

/// Lease the required topology from available chips and configure its actual placement.
pub(crate) async fn build(mut config: ServingEngineConfig) -> Result<ServingEngine, ServeError> {
    let (config, devices) = tokio::task::spawn_blocking(move || {
        let mut devices = Vec::new();
        config
            .update_models(|models| {
                for model in models {
                    if model.execution == ModelExecution::Pipeline {
                        let device = furiosa_opt_kernels::tests::open(Topology {
                            chips: u8::try_from(4).expect("H3 chip count fits in u8"),
                            pes: 8,
                        });
                        assert_eq!(
                            device.placement().chips.len(),
                            4,
                            "H3 requires exactly four chips"
                        );
                        assert_eq!(
                            device
                                .placement()
                                .chips
                                .iter()
                                .collect::<HashSet<_>>()
                                .len(),
                            4,
                            "H3 chip IDs must be distinct"
                        );
                        model.chips = device
                            .placement()
                            .chips
                            .iter()
                            .copied()
                            .map(usize::from)
                            .collect();
                        devices.push(device);
                    } else {
                        assert_eq!(model.tensor_parallel, 1, "test replicas use one chip each");
                        assert_eq!(
                            model.pipeline_parallel, 1,
                            "test replicas use one stage each"
                        );
                        model.chips.clear();
                        for _ in 0..model.data_parallel {
                            let device =
                                furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
                            model
                                .chips
                                .extend(device.placement().chips.iter().copied().map(usize::from));
                            devices.push(device);
                        }
                    }
                }
            })
            .expect("leased devices match each configured placement");
        (config, devices)
    })
    .await
    .expect("the shared device reservation queue completes");
    ServingEngine::new_with_devices(config, Some(devices)).await
}
