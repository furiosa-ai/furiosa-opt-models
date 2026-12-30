//! How the checkpoint of a decoder must store its projections, for the load to read them.

use super::quantization::QuantConfig;
use crate::Error;
use crate::checkpoint::View;
use crate::checkpoint::config::fixed;
use furiosa_opt_kernels::tensor::quantization::Quantization;

/// The weights a decoder's projections read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Projections {
    /// BF16 weights as stored.
    Dense,
    /// BF16 weights that the load quantizes.
    AtLoad,
    /// Weights the checkpoint stores quantized.
    Stored(Quantization),
}

impl Projections {
    /// Refuses `source` unless it holds these weights and its load quantizes them as they need. A
    /// quantized checkpoint leaves the modules `excluded` names in BF16, in any order.
    pub(crate) fn admits(self, source: View<'_>, excluded: &[&str]) -> Result<(), Error> {
        const DECLARED: &str = "config.json:quantization_config";
        let declared = source
            .declaration()?
            .map(QuantConfig::parse)
            .transpose()
            .map_err(|refusal| refusal.at(DECLARED))?;
        let unsupported = |name: &str, reason: String| {
            Err(Error::Unsupported {
                name: name.into(),
                reason,
            })
        };
        let stored = declared.as_ref().map(|declared| declared.quantization);
        match (self, stored, source.quantization()) {
            (Self::Dense, None, None) | (Self::AtLoad, None, Some(_)) => return Ok(()),
            (Self::Stored(compiled), Some(found), None) if compiled == found => {}
            (_, Some(found), _) => {
                return unsupported(DECLARED, format!("found {found:?}, compiled {self:?}"));
            }
            (Self::Stored(_), None, None) => {
                return unsupported(DECLARED, format!("found none, compiled {self:?}"));
            }
            (_, None, Some(_)) => {
                return unsupported(
                    "quantization",
                    format!("the load quantizes the checkpoint, compiled {self:?}"),
                );
            }
            (Self::AtLoad, None, None) => {
                return unsupported(
                    "quantization",
                    format!("the load reads the checkpoint as stored, compiled {self:?}"),
                );
            }
        }
        let Some(declared) = declared else {
            return Ok(());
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
