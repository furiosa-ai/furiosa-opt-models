//! Resolve model tags against the revision inventory shipped with this build.

use serde_json::Value;
use std::sync::OnceLock;

/// The pinned revision for a model or fixture tag, or `None` for an unknown tag.
pub(crate) fn revision(tag: &str) -> Option<&'static str> {
    static INVENTORY: OnceLock<Value> = OnceLock::new();
    let inventory = INVENTORY.get_or_init(|| {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../docs/models/inventory.json"
        )))
        .expect("the model inventory is valid JSON")
    });
    ["models", "fixtures"]
        .into_iter()
        .flat_map(|section| inventory[section].as_array().into_iter().flatten())
        .find(|entry| entry["id"].as_str() == Some(tag))
        .and_then(|entry| entry["revision"].as_str())
}

#[cfg(test)]
mod tests {
    /// Both inventory sections resolve their pinned revisions; unknown tags remain absent.
    #[test]
    fn resolves_model_fixture_and_unknown_tags() {
        let inventory: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../docs/models/inventory.json"
        )))
        .unwrap();
        for section in ["models", "fixtures"] {
            let entry = &inventory[section][0];
            let tag = entry["id"].as_str().unwrap();
            let revision = entry["revision"].as_str().unwrap();
            assert_eq!(super::revision(tag), Some(revision));
        }
        assert_eq!(super::revision("unknown/model"), None);
    }
}
