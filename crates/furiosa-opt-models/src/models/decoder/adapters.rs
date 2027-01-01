//! The LoRA adapters a decoder's calls run their requests with.
//!
//! - An adapter is a PEFT checkpoint loaded onto a device as the decoder's adapter tree
//!   (`decoder::Adapter`). Nothing changes it, so a call reads it where it lies: a framework makes
//!   an adapter active by putting it in a slot of the list it calls with, without a copy.
//! - A call holds at most [`SLOTS`] adapters, and each slot's update runs on every row: a slot no
//!   request names reads another slot's adapter, its selection zero on every row.
//! - A slot's selection of the call's rows, one on the rows of the requests that name the slot and
//!   zero on every other, is packed with the call's metadata, once for each rank width.
//! - A decoder backend loads and reads its adapters as an [`Adapter`], the tree's type erased:
//!   an adapter belongs to the decoder's type on a device, not to one load of it.

use crate::Error;
use crate::checkpoint::{Checkpoint, Load, Loader, Transfer, transfer};
use crate::models::arrays::Arrays;
use crate::models::{Parameters, parameters};
use crate::tensor::{Dtype, Memory, Tensor, alias, device, host};
use furiosa_opt_kernels::models::decoder::RANK;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Adapters one call runs at most: a policy, as each adds its update to every adapted projection of
/// every row whether a row names it or not.
pub(crate) const SLOTS: usize = 2;

const FACTORS: [&str; 2] = ["lora_A.weight", "lora_B.weight"];

struct LoraConfig {
    rank: usize,
    scale: f32,
}

struct UnsupportedField {
    field: &'static str,
    unset: fn(&Value) -> bool,
    adds: &'static str,
}

impl UnsupportedField {
    const fn new(field: &'static str, adds: &'static str) -> Self {
        Self {
            field,
            unset: |value| match value {
                Value::Null | Value::Bool(false) => true,
                Value::Array(values) => values.is_empty(),
                Value::Object(entries) => entries.is_empty(),
                _ => false,
            },
            adds,
        }
    }
}

const UNSUPPORTED_FIELDS: [UnsupportedField; 15] = [
    UnsupportedField::new("use_dora", "DoRA magnitudes"),
    UnsupportedField {
        field: "bias",
        unset: |value| value.is_null() || value == "none",
        adds: "bias terms",
    },
    UnsupportedField::new("lora_bias", "bias terms"),
    UnsupportedField::new("modules_to_save", "replaced modules"),
    UnsupportedField::new("rank_pattern", "per-module ranks"),
    UnsupportedField::new("alpha_pattern", "per-module scales"),
    UnsupportedField::new("fan_in_fan_out", "transposed factors"),
    UnsupportedField::new("trainable_token_indices", "trained token embeddings"),
    UnsupportedField::new("target_parameters", "adapted parameters"),
    UnsupportedField::new("alora_invocation_tokens", "activated LoRA"),
    UnsupportedField::new("use_qalora", "QA-LoRA pooling"),
    UnsupportedField::new("layer_replication", "replicated layers"),
    UnsupportedField::new("use_bdlora", "block-diagonal factors"),
    UnsupportedField::new("arrow_config", "Arrow routing"),
    UnsupportedField::new("kasa_config", "KaSA singular values"),
];

impl TryFrom<&Checkpoint> for LoraConfig {
    type Error = Error;

    fn try_from(checkpoint: &Checkpoint) -> Result<Self, Error> {
        const CONFIG: &str = "adapter_config.json";
        let config = checkpoint
            .configs
            .get(CONFIG)
            .ok_or_else(|| Error::Missing(vec![CONFIG.into()]))?;
        let name = |field: &str| format!("{CONFIG}:{field}");
        let invalid = |field: &str, reason: String| Error::InvalidData {
            name: name(field),
            reason,
        };
        if let Some(kind) = config.get("peft_type").filter(|kind| *kind != "LORA") {
            return Err(invalid("peft_type", format!("{kind}, not LORA")));
        }
        if let Some(UnsupportedField { field, adds, .. }) = UNSUPPORTED_FIELDS.iter().find(|item| {
            config
                .get(item.field)
                .is_some_and(|value| !(item.unset)(value))
        }) {
            return Err(Error::Unsupported {
                name: name(field),
                reason: format!("it adds {adds}, which no term holds"),
            });
        }
        let rank = (config.get("r").and_then(Value::as_u64))
            .filter(|&rank| rank > 0)
            .ok_or_else(|| invalid("r", "not a positive integer".into()))?
            as usize;
        if rank > RANK {
            return Err(Error::Unsupported {
                name: name("r"),
                reason: format!("{rank}, past the rank {RANK} a term holds"),
            });
        }
        let alpha = config
            .get("lora_alpha")
            .map_or(Some(8.0), Value::as_f64)
            .ok_or_else(|| invalid("lora_alpha", "not a number".into()))?;
        let rslora = match config.get("use_rslora") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(rslora)) => *rslora,
            Some(other) => return Err(invalid("use_rslora", format!("{other}, not a boolean"))),
        };
        let denominator = match rslora {
            true => (rank as f64).sqrt(),
            false => rank as f64,
        };
        let scale = (alpha / denominator) as f32;
        if !scale.is_finite() {
            return Err(invalid(
                "lora_alpha",
                format!("{alpha} scales the update by {scale} in FP32"),
            ));
        }
        Ok(Self { rank, scale })
    }
}

impl LoraConfig {
    /// `checkpoint` with its factors in FP32, the second of each pair scaled as its config says.
    fn scale(checkpoint: &Checkpoint) -> Result<Checkpoint, Error> {
        let Self { rank, scale } = Self::try_from(checkpoint)?;
        let factor = |name: &str| {
            FACTORS.iter().enumerate().find_map(|(at, factor)| {
                let module = name.strip_suffix(factor)?.strip_suffix('.')?;
                Some((module.to_string(), at))
            })
        };
        let mut pairs: BTreeMap<String, [bool; 2]> = BTreeMap::new();
        for (module, at) in checkpoint.tensors.keys().filter_map(|name| factor(name)) {
            pairs.entry(module).or_default()[at] = true;
        }
        let missing: Vec<String> = pairs
            .iter()
            .flat_map(|(module, held)| {
                FACTORS
                    .iter()
                    .zip(held)
                    .filter(|(_, held)| !**held)
                    .map(move |(factor, _)| format!("{module}.{factor}"))
            })
            .collect();
        if !missing.is_empty() {
            return Err(Error::missing(missing));
        }
        let mut tensors = checkpoint.tensors.clone();
        for (name, stored) in &mut tensors {
            let Some((_, at)) = factor(name) else {
                continue;
            };
            let invalid = |reason: String| Error::InvalidData {
                name: name.clone(),
                reason,
            };
            let shape = stored.shape();
            if shape.len() != 2 {
                return Err(invalid(format!("shape {shape:?}, not a matrix")));
            }
            if shape[at] != rank {
                let reason = format!(
                    "shape {shape:?}, of rank {}, not the configured {rank}",
                    shape[at]
                );
                return Err(invalid(reason));
            }
            let values = stored
                .view()
                .floats()
                .ok_or_else(|| invalid(format!("stored as {}, not a float", stored.dtype())))?;
            let times = if at == 1 { scale } else { 1.0 };
            let bytes = values
                .into_iter()
                .flat_map(|value| (times * value).to_le_bytes())
                .collect();
            *stored = Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), Dtype::F32)?;
        }
        Ok(Checkpoint::from_tensors(tensors))
    }

    /// The scaled layers `checkpoint` stores; every key PEFT saves outside them is refused.
    fn load<T: Load>(checkpoint: &Checkpoint) -> Result<T, Error> {
        const LAYERS: &str = "base_model.model.model.layers";
        let source = Self::scale(checkpoint)?;
        Loader::new(&source).strict(|l| l.field(LAYERS, Load::load))
    }
}

/// A LoRA adapter in memory `X`, which requests of its model type run with once on a device.
#[derive(Debug)]
pub struct Adapter<X: Memory = device::Dram> {
    parameters: Arc<Parameters<X>>,
}

impl<X: Memory> Clone for Adapter<X> {
    fn clone(&self) -> Self {
        Self {
            parameters: Arc::clone(&self.parameters),
        }
    }
}

impl<X: Memory> PartialEq for Adapter<X> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.parameters, &other.parameters)
    }
}

impl<X: Memory> Eq for Adapter<X> {}

impl<X: Memory> From<Parameters<X>> for Adapter<X> {
    fn from(parameters: Parameters<X>) -> Self {
        Self {
            parameters: Arc::new(parameters),
        }
    }
}

impl parameters::Ops {
    /// Those of the adapter tree `T`, whose terms a load scales as the adapter's config says.
    const fn adapter<T>() -> Self
    where
        T: Transfer<In<Dram> = T> + Send + Sync + 'static,
        T::In<host::Storage>: Load + 'static,
        T::In<host::Dram>: Send + Sync + 'static,
    {
        Self {
            stage: |checkpoint, _| {
                Ok(Box::new(transfer::stage::<T>(&LoraConfig::load(
                    checkpoint,
                )?)?))
            },
            load: |checkpoint, _, device| {
                let loaded = transfer::load::<T>(&LoraConfig::load(checkpoint)?, device)?;
                Ok(Box::new((loaded, Arc::new(()))))
            },
            update: None,
            ..Self::tree::<T, ()>()
        }
    }
}

impl Adapter<host::Storage> {
    /// The adapter tree `T` that `checkpoint` holds, once its LoRA config is one the terms serve.
    pub(crate) fn stored<T>(checkpoint: &Checkpoint) -> Result<Self, Error>
    where
        T: Transfer<In<Dram> = T> + Send + Sync + 'static,
        T::In<host::Storage>: Load + 'static,
        T::In<host::Dram>: Send + Sync + 'static,
    {
        let _ = LoraConfig::try_from(checkpoint)?;
        let ops = const { &parameters::Ops::adapter::<T>() };
        Ok(Parameters::new(checkpoint.clone(), (), ops).into())
    }

    /// Stage this adapter's terms from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<Adapter<host::Dram>, Error> {
        Ok(self.parameters.to_host()?.into())
    }

    /// Load this adapter's terms from its checkpoint into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Adapter<device::Dram>, Error> {
        Ok(self.parameters.to_device(device)?.into())
    }
}

impl Adapter<host::Dram> {
    /// Upload this adapter's host-staged terms into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Adapter<device::Dram>, Error> {
        Ok(self.parameters.to_device(device)?.into())
    }
}

impl Adapter<device::Dram> {
    /// The loaded `tree` as an adapter, for tests that load no checkpoint.
    #[cfg(test)]
    pub(super) fn new<T>(tree: T) -> Self
    where
        T: Transfer<In<Dram> = T> + Send + Sync + 'static,
        T::In<host::Storage>: Load + 'static,
        T::In<host::Dram>: Send + Sync + 'static,
    {
        let ops = const { &parameters::Ops::adapter::<T>() };
        Parameters::hold((tree, Arc::new(())), ops).into()
    }

    /// Download this adapter's terms into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Adapter<host::Dram>, Error> {
        Ok(self.parameters.to_host(device)?.into())
    }

    /// The tree of a decoder whose adapters are `A`s; refused as an adapter of another model.
    pub(crate) fn of<A: 'static>(&self) -> Result<&A, Error> {
        let placed = self.parameters.loaded()?.downcast_ref::<(A, Arc<()>)>();
        placed
            .map(|(tree, _)| tree)
            .ok_or_else(|| Error::invalid("an adapter was loaded for another model"))
    }

    /// The adapter tree of each slot of a call that runs `adapters`, a slot past them holding the
    /// first; none when it runs none.
    pub(super) fn held<A: 'static>(adapters: &[Self]) -> Result<Option<[&A; SLOTS]>, Error> {
        let trees = (adapters.iter().map(Self::of::<A>)).collect::<Result<Vec<_>, _>>()?;
        let first = trees.first().copied();
        Ok(
            first
                .map(|first| std::array::from_fn(|slot| trees.get(slot).copied().unwrap_or(first))),
        )
    }

    /// Each slot's selection of a call's rows as `[R, K]` BF16 values in I32 words, where `rows` hold
    /// the slot of each row's adapter: a row's `K` values are one when it runs with the slot's adapter
    /// and zero otherwise, and the rows past the call's are zero.
    pub(super) fn selections<R: AxisName, K: AxisName>(
        rows: &[Option<usize>],
    ) -> [(Vec<i32>, usize); SLOTS] {
        const { assert!((R::SIZE * K::SIZE).is_multiple_of(2)) };
        std::array::from_fn(|slot| {
            let values: Vec<bf16> = (0..R::SIZE)
                .flat_map(|row| {
                    let selected = rows.get(row).copied().flatten() == Some(slot);
                    std::iter::repeat_n(bf16::from_f32(f32::from(u8::from(selected))), K::SIZE)
                })
                .collect();
            let words: Vec<i32> = bytemuck::pod_collect_to_vec(&bf16::to_buf(&values));
            let capacity = words.len();
            (words, capacity)
        })
    }

    /// The selections that [`Self::selections`] packed, a slot's view of `K` rank columns each, which the
    /// next of `views` hold.
    pub(super) fn selected<R: AxisName, K: AxisName>(
        views: &mut impl Iterator<Item = HbmBuffer>,
    ) -> Result<[HbmTensor<bf16, m![1], m![R, K]>; SLOTS], Error> {
        let views = (0..SLOTS)
            .map(|_| Ok(alias(&Arrays::next(views)?, ..)?))
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(views
            .try_into()
            .unwrap_or_else(|_| unreachable!("a view a slot")))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use furiosa_opt_kernels::tensor::memory::{Memory, Patch, Visit};

    /// An adapter tree of no parameters, told apart by its value.
    #[derive(Debug, PartialEq)]
    pub(crate) struct MockTree(pub(crate) u32);

    impl Load for MockTree {
        fn load(_: &mut Loader<'_>) -> Result<Self, Error> {
            Ok(Self(7))
        }
    }

    impl Transfer for MockTree {
        type In<X: Memory> = Self;

        fn map<'a, Old: Memory, New: Memory, V: Visit<'a, Old, New>>(
            from: &'a Self,
            _: &mut V,
        ) -> Result<Self, V::Error> {
            Ok(Self(from.0))
        }

        fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
            _: &mut Self,
            _: &'a Self,
            _: &mut V,
        ) -> Result<(), V::Error> {
            Ok(())
        }
    }

    /// An adapter keeps its tree across memories and refuses a bad config or another model.
    #[test]
    fn transitions_adapter_across_memories() -> Result<(), Error> {
        let lora = |rank: usize| Checkpoint {
            configs: [(
                "adapter_config.json".into(),
                serde_json::json!({
                    "peft_type": "LORA",
                    "r": rank,
                    "lora_alpha": 8,
                }),
            )]
            .into(),
            ..Default::default()
        };
        let (valid, invalid) = (lora(4), lora(64));
        assert!(matches!(
            Adapter::<host::Storage>::stored::<MockTree>(&Checkpoint::default()),
            Err(Error::Missing(names)) if names == ["adapter_config.json"]
        ));
        assert!(matches!(
            Adapter::<host::Storage>::stored::<MockTree>(&invalid),
            Err(Error::Unsupported { name, .. }) if name == "adapter_config.json:r"
        ));

        let storage = Adapter::<host::Storage>::stored::<MockTree>(&valid).unwrap();
        assert_eq!(storage, storage.clone());
        let host = storage.to_host().unwrap();
        assert_eq!(host, host.clone());

        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let loaded = host.to_device(&mut device).unwrap();
        assert_eq!(loaded.of::<MockTree>()?.0, 7);
        assert!(matches!(loaded.of::<u32>(), Err(Error::InvalidInput(_))));
        let roundtrip = loaded
            .to_host(&mut device)
            .unwrap()
            .to_device(&mut device)
            .unwrap();
        assert_eq!(roundtrip.of::<MockTree>()?.0, 7);
        assert_ne!(loaded, roundtrip);

        let direct = storage.to_device(&mut device).unwrap();
        assert_eq!(direct.of::<MockTree>()?.0, 7);

        let loaded = Adapter::new(MockTree(42));
        assert_eq!(loaded, loaded.clone());
        assert_ne!(loaded, Adapter::new(MockTree(42)));
        assert_eq!(*loaded.of::<MockTree>()?, MockTree(42));
        Ok(())
    }
}
