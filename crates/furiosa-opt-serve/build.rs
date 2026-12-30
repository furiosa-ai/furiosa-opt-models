use std::{env, fs, path::PathBuf};

const METRIC_NAMES: [&str; 6] = [
    "REPLICA_QUEUED_REQUESTS_METRIC",
    "REPLICA_RUNNING_REQUESTS_METRIC",
    "REPLICA_RESERVED_TOKENS_METRIC",
    "KV_CACHE_BLOCKS_CAPACITY_METRIC",
    "KV_CACHE_BLOCKS_RESIDENT_METRIC",
    "KV_CACHE_USAGE_RATIO_METRIC",
];

fn main() {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let metrics_path = manifest_dir.join("python/furiosa_opt_serve_ray/replica_load_metrics.toml");
    println!("cargo:rerun-if-changed={}", metrics_path.display());

    let source = fs::read_to_string(&metrics_path).expect("read replica load metric names");
    let metrics: toml::Table = toml::from_str(&source).expect("parse replica load metric names");
    let mut generated = String::new();
    for name in METRIC_NAMES {
        let value = metrics
            .get(name)
            .and_then(toml::Value::as_str)
            .unwrap_or_else(|| {
                panic!(
                    "missing string metric name {name} in {}",
                    metrics_path.display()
                )
            });
        generated.push_str(&format!("pub(crate) const {name}: &str = {value:?};\n"));
    }

    let output_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(output_dir.join("replica_load_metric_names.rs"), generated)
        .expect("write generated replica load metric names");
}
