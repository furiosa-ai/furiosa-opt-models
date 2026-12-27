//! Every size of the kernel catalog reads its own published config and refuses what it does not
//! hold.
//!
//! - A published config is a file of a Hugging Face hub repository at a pinned commit, fetched once
//!   into the cache that the integration tests share, so a later run opens no connection.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::Family;
use crate::checkpoint::Checkpoint;

mod autoencoder;
mod bamba;
mod deepseek_v2;
mod dit;
mod flux;
mod llava;
mod mamba;
mod mamba2;
mod mixtral;
mod mllama;
mod olmoe;
mod qwen3_moe;
mod t5;
mod whisper;

/// A folder of a hub repository at a commit.
#[derive(Debug)]
struct Published {
    repo: &'static str,
    revision: &'static str,
    folder: &'static str,
}

impl Published {
    /// The root folder of `repo` at the commit `revision`.
    const fn new(repo: &'static str, revision: &'static str) -> Self {
        Self {
            repo,
            revision,
            folder: "",
        }
    }

    /// The folder `folder` of this repository, as a pipeline holds a component.
    const fn folder(self, folder: &'static str) -> Self {
        Self { folder, ..self }
    }

    /// The folder's config, as a checkpoint reads it.
    fn config(&self) -> Value {
        let home = std::env::var_os("HF_HOME").map(PathBuf::from);
        let home = home.unwrap_or_else(|| std::env::home_dir().unwrap().join(".cache/huggingface"));
        let cached = home
            .join("assets/furiosa-opt-models")
            .join(self.repo.replace('/', "--"))
            .join(self.revision)
            .join(self.folder)
            .join("config.json");
        if !cached.exists() {
            let folder = cached.parent().unwrap();
            std::fs::create_dir_all(folder).unwrap();
            // Renamed into place whole, so a test running beside this one never reads a part.
            let mut written = tempfile::NamedTempFile::new_in(folder).unwrap();
            written.write_all(&self.fetch(&home)).unwrap();
            written.persist(&cached).unwrap();
        }
        // The cached folder may hold safetensors cut to their headers, which `from_dir` refuses.
        let folder = tempfile::tempdir().unwrap();
        std::fs::copy(cached, folder.path().join("config.json")).unwrap();
        Checkpoint::from_dir(folder.path()).unwrap().config
    }

    /// The bytes of the folder's config on the hub, read with the token stored in `home`, if any.
    fn fetch(&self, home: &Path) -> Vec<u8> {
        let path = Path::new(self.folder).join("config.json");
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repo,
            self.revision,
            path.display()
        );
        let config = ureq::Agent::config_builder()
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::SameHost)
            .build();
        let mut request = ureq::Agent::new_with_config(config).get(&url);
        if let Ok(token) = std::fs::read_to_string(home.join("token")) {
            request = request.header("Authorization", format!("Bearer {}", token.trim()));
        }
        request
            .call()
            .and_then(|mut response| response.body_mut().read_to_vec())
            .unwrap_or_else(|error| panic!("{url}: {error}"))
    }
}

/// `S` parses `config`, the parsed size dropped.
fn parse<S: Family>(config: &Value) -> io::Result<()> {
    S::parse(config).map(drop)
}

/// That `error`, a size's refusal of `config`, names a field where `config` differs from `own`, the
/// size's own config, with both values.
fn refuses_by_difference(error: &io::Error, config: &Value, own: &Value) {
    let reason = error.to_string();
    let text = |value: &Value| value.as_str().map_or(value.to_string(), str::to_owned);
    let field = reason
        .split_once(": ")
        .map_or(reason.as_str(), |(field, _)| field);
    let (found, held) = (text(&config[field]), text(&own[field]));
    assert_ne!(found, held, "{reason}");
    let named = reason.starts_with(&format!("{field}: {found}, ")) && reason.ends_with(&held);
    assert!(named, "{reason}");
}
