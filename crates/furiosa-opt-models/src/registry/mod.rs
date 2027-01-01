//! The registry: the implementations of each kind of model, by the architecture a checkpoint names.
//!
//! - An [`Entry`] is one implementation of an architecture at one size: `check` refuses a
//!   checkpoint it does not serve, from its config and tensor names alone, and `program` moves its
//!   parameters and runs it. Each kind of root has a table of its own.
//! - [`select`] picks the one entry of a table that serves a checkpoint. An architecture the table
//!   does not list is `Unsupported`.

mod decoder;
mod diffusion;
mod encoder;

pub(crate) use decoder::DECODERS;
pub(crate) use diffusion::DIFFUSIONS;
pub(crate) use encoder::{AUDIO_ENCODERS, VISION_ENCODERS};

use crate::Error;
use crate::checkpoint::{Checkpoint, Quantization};
use crate::models::Options;

/// One implementation of an architecture at one size, which runs as `Program` says.
#[derive(Debug)]
pub(crate) struct Entry<Program> {
    pub(crate) architecture: &'static str,
    /// The size, as the hub spells it.
    pub(crate) size: &'static str,
    pub(crate) chips: usize,
    /// The prefix a checkpoint it serves stores its tensors under.
    pub(crate) scope: &'static str,
    /// Refuses a checkpoint that it does not serve.
    pub(crate) check: fn(&Checkpoint) -> Result<(), Error>,
    /// Whether its load quantizes the BF16 projections of a checkpoint it serves.
    pub(crate) quantizes: bool,
    /// How its parameters move and its calls run.
    pub(crate) program: Program,
}

impl<Program> Entry<Program> {
    /// This entry, for checkpoints that store its tensors under `scope` and not at their root.
    pub(crate) const fn scoped(mut self, scope: &'static str) -> Self {
        self.scope = scope;
        self
    }

    /// This entry, whose load quantizes the BF16 projections of a checkpoint it serves.
    pub(crate) const fn quantizing(mut self) -> Self {
        self.quantizes = true;
        self
    }

    /// Refuses `checkpoint` unless this entry serves it, loaded as `quantization` asks.
    fn serves(
        &self,
        checkpoint: &Checkpoint,
        quantization: Option<Quantization>,
    ) -> Result<(), Error> {
        let reason = match (quantization, self.quantizes) {
            (Some(_), false) => "the load quantizes the checkpoint, the implementation does not",
            (None, true) => {
                "the load reads the checkpoint as stored, the implementation quantizes it"
            }
            (Some(_), true) | (None, false) => return (self.check)(checkpoint),
        };
        Err(Error::Unsupported {
            name: "quantization".into(),
            reason: reason.into(),
        })
    }
}

/// The one of `entries` that serves `checkpoint` as `asked`, its projections quantized by the load as
/// `quantization` says. Its architecture is the one the options name, else the first of those the
/// checkpoint names that the table lists.
pub(crate) fn select<Program>(
    entries: &'static [Entry<Program>],
    checkpoint: &Checkpoint,
    asked: &impl AsRef<Options>,
    quantization: Option<Quantization>,
) -> Result<&'static Entry<Program>, Error> {
    let options = asked.as_ref();
    if options.chips == Some(0) {
        return Err(Error::InvalidInput(
            "chips: a model loads onto at least one chip".into(),
        ));
    }
    let names = match &options.architecture {
        Some(name) => vec![name.as_str()],
        None => checkpoint.architectures()?,
    };
    let mut listed =
        (names.iter()).filter(|&&name| entries.iter().any(|entry| entry.architecture == name));
    let Some(&name) = listed.next() else {
        return Err(Error::Unsupported {
            name: names.join(", "),
            reason: "no model of this kind is implemented".into(),
        });
    };
    let (mut served, mut refused) = (Vec::new(), Vec::new());
    for entry in (entries.iter()).filter(|entry| entry.architecture == name) {
        match entry.serves(checkpoint, quantization) {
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
            let sizes: Vec<_> = several.iter().map(|chosen| chosen.size).collect();
            return Err(invalid(format!(
                "implementations of sizes {} all serve the checkpoint",
                sizes.join("; ")
            )));
        }
    };
    match options.chips {
        Some(chips) if chips != entry.chips => Err(Error::Unsupported {
            name: "chips".into(),
            reason: format!(
                "the {name} {} implementation runs on {} chips, not {chips}",
                entry.size, entry.chips
            ),
        }),
        _ => Ok(entry),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    /// Serves the checkpoints whose config's `size` is `size` or `every`.
    fn sized(source: &Checkpoint, size: &str) -> Result<(), Error> {
        match source.config()["size"].as_str() {
            Some(found) if found == size || found == "every" => Ok(()),
            _ => Err(Error::InvalidData {
                name: "config.json:size".into(),
                reason: format!("not {size}"),
            }),
        }
    }

    static SIZES: [Entry<()>; 3] = [
        Entry {
            architecture: "Causal",
            size: "small",
            chips: 2,
            scope: "",
            check: |source| sized(source, "small"),
            quantizes: false,
            program: (),
        },
        Entry {
            architecture: "Causal",
            size: "large",
            chips: 2,
            scope: "",
            check: |source| sized(source, "large"),
            quantizes: false,
            program: (),
        },
        Entry {
            architecture: "Lone",
            size: "small",
            chips: 1,
            scope: "",
            check: |source| sized(source, "small"),
            quantizes: false,
            program: (),
        },
    ];

    fn choose(config: Value, options: &Options) -> Result<(&'static str, &'static str), Error> {
        let checkpoint = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            ..Default::default()
        };
        select(&SIZES, &checkpoint, options, None).map(|chosen| (chosen.architecture, chosen.size))
    }

    /// The one entry that matches the config is chosen; a config none serves is refused with
    /// each one's refusal, or a lone one's own, and one that several serve is refused.
    #[test]
    fn selects_the_one_entry_that_serves_the_config() {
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

    /// An entry serves a load that quantizes exactly when its own does, whatever else it checks.
    #[test]
    fn selects_by_whether_the_load_quantizes() {
        const fn entry(size: &'static str) -> Entry<()> {
            Entry {
                architecture: "Causal",
                size,
                chips: 1,
                scope: "",
                check: |_| Ok(()),
                quantizes: false,
                program: (),
            }
        }
        static BOTH: [Entry<()>; 2] = [entry("stored"), entry("quantized").quantizing()];
        let config = json!({"architectures": ["Causal"]});
        let checkpoint = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            ..Default::default()
        };
        let choose = |entries, quantization| {
            select(entries, &checkpoint, &Options::new(), quantization).map(|entry| entry.size)
        };
        let asked = Some(Quantization::Fp8Tensor);
        assert_eq!(choose(&BOTH, None).unwrap(), "stored");
        assert_eq!(choose(&BOTH, asked).unwrap(), "quantized");
        for (entries, quantization) in [(&BOTH[..1], asked), (&BOTH[1..], None)] {
            assert!(matches!(
                choose(entries, quantization),
                Err(Error::Unsupported { name, .. }) if name == "quantization"
            ));
        }
    }

    /// Options name the architecture over the config and must ask for the entry's own chips.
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
