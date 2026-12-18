//! Regenerate the checked-in capability report from the compiled Reference registry.
//! Run with cargo furiosa-opt run -p furiosa-opt-serve --example generate_capability_matrix --release --locked.

#[path = "../tests/serving_capability_matrix.rs"]
mod matrix;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let inventory = std::fs::read_to_string(root.join("docs/models/inventory.json"))?;
    let profiles = std::fs::read_to_string(root.join("docs/models/serving-profiles.json"))?;
    let report = matrix::generate_serving_capability_matrix(&inventory, &profiles)
        .map_err(std::io::Error::other)?;
    let mut bytes = serde_json::to_vec_pretty(&report)?;
    bytes.push(b'\n');
    std::fs::write(
        root.join("docs/models/serving-capability-matrix.json"),
        bytes,
    )?;
    Ok(())
}
