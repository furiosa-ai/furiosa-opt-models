//! How the checkpoint of a decoder must store its projections, for the load to read them.

use super::quantization::QuantConfig;
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::fixed;
use furiosa_opt_kernels::tensor::quantization::Quantization;

/// The parameters a decoder's projections read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Projections {
    /// BF16 ones, which the load may quantize.
    Dense,
    /// Ones the checkpoint stores quantized.
    Stored(Quantization),
}

impl Projections {
    /// Refuses `source` unless it holds these parameters. A quantized checkpoint leaves the modules
    /// `excluded` names in BF16, in any order.
    pub(crate) fn admits(self, source: &Checkpoint, excluded: &[&str]) -> Result<(), Error> {
        const DECLARED: &str = "config.json:quantization_config";
        let declared = source
            .declaration()?
            .map(QuantConfig::parse)
            .transpose()
            .map_err(|refusal| refusal.at(DECLARED))?;
        let declared = match (self, declared) {
            (Self::Dense, None) => return Ok(()),
            (Self::Stored(compiled), Some(declared)) if declared.quantization == compiled => {
                declared
            }
            (_, declared) => {
                let found = match declared {
                    Some(declared) => format!("{:?}", declared.quantization),
                    None => "none".into(),
                };
                return Err(Error::Unsupported {
                    name: DECLARED.into(),
                    reason: format!("found {found}, compiled {self:?}"),
                });
            }
        };
        // Only an NVFP4 checkpoint calibrates an E4M3 cache.
        let kv_cache = matches!(declared.quantization, Quantization::Nvfp4 { .. });
        let sorted = |mut names: Vec<_>| {
            names.sort_unstable();
            names
        };
        let found = declared.excluded.iter().map(String::as_str).collect();
        fixed("excluded modules", sorted(found), sorted(excluded.to_vec()))
            .and_then(|()| fixed("kv_cache_scheme", declared.kv_cache, kv_cache))
            .map_err(|refusal| refusal.at(DECLARED))
    }
}
