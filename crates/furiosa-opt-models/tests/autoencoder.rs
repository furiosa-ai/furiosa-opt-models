//! The model list refuses the KL autoencoder's published checkpoint until a type serves its
//! architecture.

mod common;

use furiosa_opt_models::{Decoder, Error, decoder, host};

use common::Published;

const SD_VAE_FT_MSE: Published = Published::new(
    "stabilityai/sd-vae-ft-mse",
    "31f26fdeee1355a5c34592e401dd41e45d25a493",
);

// # The published checkpoint

/// sd-vae-ft-mse's config names `AutoencoderKL`, which the model list refuses: no type serves the
/// name yet.
#[test]
fn autoencoder_is_refused_until_its_root_exists() {
    match Decoder::<host::Storage>::from_checkpoint(
        &SD_VAE_FT_MSE.checkpoint(),
        decoder::Options::new(),
    ) {
        Err(Error::Unsupported { name, reason }) => {
            assert_eq!(name, "AutoencoderKL");
            assert_eq!(reason, "no model type is implemented");
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("expected unsupported architecture"),
    }
}
