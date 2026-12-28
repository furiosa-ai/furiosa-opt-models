//! Every size of the kernel catalog reads its own published config and refuses what it does not
//! hold.

mod common;

mod configs {
    use std::io;

    use serde_json::Value;

    use super::common::Published;
    use furiosa_opt_models::checkpoint::accepts;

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

    /// That `error`, a size's refusal of `config`, names a field where `config` differs from `own`,
    /// the size's own config, with both values.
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
}
