//! The registry: the implementations of each kind of model, by the architecture a checkpoint names.
//!
//! - A [`Candidate`] implements one architecture at one size: `check` refuses a checkpoint it does
//!   not serve as the options ask, from its config and tensor names alone. Each kind of root has a
//!   table of its own, whose entries hold beside their candidate what moves its parameters and runs
//!   it.
//! - [`Candidate::select`] picks the one entry of a table that serves a checkpoint. An architecture
//!   the table does not list is `Unsupported`.

mod decoder;
mod diffusion;
mod encoder;

pub(crate) use decoder::DECODERS;
pub(crate) use diffusion::DIFFUSIONS;
pub(crate) use encoder::{AUDIO_ENCODERS, VISION_ENCODERS};

use crate::Error;
use crate::checkpoint::View;
use crate::models::Options;

/// One implementation of an architecture, opened by `Options`: what a table's entry is chosen by.
#[derive(Debug)]
pub(crate) struct Candidate<Options> {
    pub(crate) architecture: &'static str,
    /// The size, as the hub spells it.
    pub(crate) size: &'static str,
    pub(crate) chips: usize,
    /// The prefix a checkpoint it serves stores its tensors under.
    pub(crate) scope: &'static str,
    /// Refuses a checkpoint that the candidate does not serve as the options ask.
    pub(crate) check: fn(View<'_>, &Options) -> Result<(), Error>,
}

impl<Options> AsRef<Self> for Candidate<Options> {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl<Asked: AsRef<Options>> Candidate<Asked> {
    /// The one of `entries` that serves `source` as `asked`. Its architecture is the one the options
    /// name, else the first of those the checkpoint names that the table lists.
    pub(crate) fn select<Entry: AsRef<Self>>(
        entries: &'static [Entry],
        source: View<'_>,
        asked: &Asked,
    ) -> Result<&'static Entry, Error> {
        let options: &Options = asked.as_ref();
        if options.chips == Some(0) {
            return Err(Error::InvalidInput(
                "chips: a model loads onto at least one chip".into(),
            ));
        }
        let names = match &options.architecture {
            Some(name) => vec![name.as_str()],
            None => source.architectures()?,
        };
        let mut listed = (names.iter()).filter(|&&name| {
            entries
                .iter()
                .any(|entry| entry.as_ref().architecture == name)
        });
        let Some(&name) = listed.next() else {
            return Err(Error::Unsupported {
                name: names.join(", "),
                reason: "no model of this kind is implemented".into(),
            });
        };
        let (mut served, mut refused) = (Vec::new(), Vec::new());
        for entry in (entries.iter()).filter(|entry| entry.as_ref().architecture == name) {
            match (entry.as_ref().check)(source, asked) {
                Ok(()) => served.push(entry),
                Err(refusal) => refused.push(refusal),
            }
        }
        let invalid = |reason: String| Error::InvalidData {
            name: name.into(),
            reason,
        };
        let entry = match served.as_slice() {
            &[chosen] => chosen,
            [] if refused.len() == 1 => return Err(refused.remove(0)),
            [] => {
                let refused: Vec<_> = refused.iter().map(ToString::to_string).collect();
                return Err(invalid(format!(
                    "no implementation serves the checkpoint: {}",
                    refused.join("; ")
                )));
            }
            several => {
                let sizes: Vec<_> = several.iter().map(|chosen| chosen.as_ref().size).collect();
                return Err(invalid(format!(
                    "implementations of sizes {} all serve the checkpoint",
                    sizes.join("; ")
                )));
            }
        };
        let candidate = entry.as_ref();
        match options.chips {
            Some(chips) if chips != candidate.chips => Err(Error::Unsupported {
                name: "chips".into(),
                reason: format!(
                    "the {name} {} implementation runs on {} chips, not {chips}",
                    candidate.size, candidate.chips
                ),
            }),
            _ => Ok(entry),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Checkpoint;
    use serde_json::{Value, json};

    /// Serves the checkpoints whose config's `size` is `size` or `every`.
    fn sized(source: View<'_>, size: &str) -> Result<(), Error> {
        match source.config()["size"].as_str() {
            Some(found) if found == size || found == "every" => Ok(()),
            _ => Err(Error::InvalidData {
                name: "config.json:size".into(),
                reason: format!("not {size}"),
            }),
        }
    }

    static SIZES: [Candidate<Options>; 3] = [
        Candidate {
            architecture: "Causal",
            size: "small",
            chips: 2,
            scope: "",
            check: |source, _| sized(source, "small"),
        },
        Candidate {
            architecture: "Causal",
            size: "large",
            chips: 2,
            scope: "",
            check: |source, _| sized(source, "large"),
        },
        Candidate {
            architecture: "Lone",
            size: "small",
            chips: 1,
            scope: "",
            check: |source, _| sized(source, "small"),
        },
    ];

    fn choose(config: Value, options: &Options) -> Result<(&'static str, &'static str), Error> {
        let checkpoint = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            ..Default::default()
        };
        Candidate::select(&SIZES, checkpoint.view(), options)
            .map(|chosen| (chosen.architecture, chosen.size))
    }

    /// The one candidate that matches the config is chosen; a config none serves is refused with
    /// each one's refusal, or a lone one's own, and one that several serve is refused.
    #[test]
    fn selects_the_one_candidate_that_serves_the_config() {
        let sized = |name: &str, size: &str| {
            let config = json!({"architectures": [name], "size": size});
            choose(config, &Options::new())
        };
        assert_eq!(sized("Causal", "large").unwrap(), ("Causal", "large"));
        let refusal = |name, size| match sized(name, size) {
            Err(Error::InvalidData { name, reason }) => (name, reason),
            other => panic!("{size}: {other:?}"),
        };
        let unserved = concat!(
            "no implementation serves the checkpoint: ",
            "config.json:size: not small; config.json:size: not large",
        );
        assert_eq!(
            refusal("Causal", "huge"),
            ("Causal".into(), unserved.into())
        );
        let several = "implementations of sizes small; large all serve the checkpoint";
        assert_eq!(
            refusal("Causal", "every"),
            ("Causal".into(), several.into())
        );
        let lone = ("config.json:size".into(), "not small".into());
        assert_eq!(refusal("Lone", "huge"), lone);
    }

    /// The architecture is the first the table lists of the config's `architectures`, then its
    /// `_class_name`; names it lists none of are unsupported, and a config without one is invalid.
    #[test]
    fn selects_the_first_listed_architecture() {
        let small = |mut config: Value| {
            config["size"] = json!("small");
            choose(config, &Options::new())
        };
        for config in [
            json!({"architectures": ["Unknown", "Lone", "Causal"]}),
            json!({"architectures": ["Unknown"], "_class_name": "Lone"}),
        ] {
            assert_eq!(small(config).unwrap(), ("Lone", "small"));
        }
        assert!(matches!(
            small(json!({"architectures": ["Unknown", "causal"]})),
            Err(Error::Unsupported { name, .. }) if name == "Unknown, causal"
        ));
        assert!(matches!(
            small(json!({})),
            Err(Error::InvalidData { name, .. }) if name == "config.json:architectures"
        ));
    }

    /// Options name the architecture over the config and must ask for the candidate's own chips.
    #[test]
    fn follows_the_options() {
        let config = || json!({"architectures": ["Lone"], "size": "small"});
        let named = Options::new().architecture("Causal").chips(2);
        assert_eq!(choose(config(), &named).unwrap(), ("Causal", "small"));
        assert!(matches!(
            choose(config(), &Options::new().chips(0)),
            Err(Error::InvalidInput(reason)) if reason.starts_with("chips: ")
        ));
        assert!(matches!(
            choose(config(), &Options::new().chips(2)),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
    }
}
