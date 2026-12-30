use std::{env, fs, path::PathBuf};

fn main() {
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let metrics_path = manifest_dir.join("telemetry/replica_load_metrics.toml");
    println!("cargo:rerun-if-changed={}", metrics_path.display());

    let source = fs::read_to_string(&metrics_path).expect("read replica load metric names");
    let metrics: toml::Table = toml::from_str(&source).expect("parse replica load metric names");
    let mut generated = String::new();
    for (name, value) in metrics {
        let value = value.as_str().unwrap_or_else(|| {
            panic!(
                "metric name {name} must be a string in {}",
                metrics_path.display()
            )
        });
        generated.push_str(&format!("pub(crate) const {name}: &str = {value:?};\n"));
    }

    let output_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(output_dir.join("replica_load_metric_names.rs"), generated)
        .expect("write generated replica load metric names");
}
