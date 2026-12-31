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

use super::Metadata;
use crate::Error;
use crate::checkpoint::{Checkpoint, Load, Loader, Transfer, tree};
use crate::models::{Parameters, Weights, viewed};
use crate::tensor::{Dtype, Tensor, alias, device, host};
use furiosa_opt_kernels::models::decoder::RANK;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use serde_json::Value;
use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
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

fn scaled(checkpoint: &Checkpoint) -> Result<Checkpoint, Error> {
    let LoraConfig { rank, scale } = LoraConfig::try_from(checkpoint)?;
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
    Ok(Checkpoint {
        tensors,
        ..Default::default()
    })
}

/// The prefix of an adapter's layers in a PEFT checkpoint.
const LAYERS: &str = "base_model.model.model.layers";

/// An adapter's tree on a device, whose terms a load scales as the adapter's config says.
struct Terms<T>(T);

impl<T: Transfer<In<host::Storage>: Load>> Terms<T> {
    /// The scaled layers `checkpoint` stores; every key PEFT saves outside them is refused.
    fn stored(checkpoint: &Checkpoint) -> Result<T::In<host::Storage>, Error> {
        let source = scaled(checkpoint)?;
        Loader::new(source.view()).strict(|l| l.field("layers", LAYERS, Load::load))
    }
}

impl<T> Weights for Terms<T>
where
    T: Transfer<In<Dram> = T>,
    T::In<host::Storage>: Load,
    T::In<host::Dram>: Send + Sync + 'static,
{
    type Opening = ();
    type Staged = T::In<host::Dram>;

    fn stage(checkpoint: &Checkpoint, (): &()) -> Result<Self::Staged, Error> {
        tree::stage::<T>(&Self::stored(checkpoint)?)
    }

    fn load(checkpoint: &Checkpoint, (): &(), device: &mut Device) -> Result<Self, Error> {
        tree::load::<T>(&Self::stored(checkpoint)?, device).map(Self)
    }

    fn upload(staged: &Self::Staged, (): &(), device: &mut Device) -> Result<Self, Error> {
        tree::upload::<T>(staged, device).map(Self)
    }

    fn download(&self, device: &mut Device) -> Result<Self::Staged, Error> {
        tree::download::<T>(&self.0, device)
    }
}

/// An adapter tree in whichever memory it is in, its type erased.
trait ErasedAdapter: Send + Sync {
    /// Reads a stored adapter without a device, or downloads a loaded one from `device`.
    fn to_host(&self, device: Option<&mut Device>) -> Result<Arc<dyn ErasedAdapter>, Error>;

    fn to_device(&self, device: &mut Device) -> Result<Arc<dyn ErasedAdapter>, Error>;

    /// The loaded tree.
    fn tree(&self) -> Result<&(dyn Any + Send + Sync), Error>;
}

impl<T> ErasedAdapter for Parameters<Terms<T>>
where
    T: Transfer<In<Dram> = T> + Send + Sync + 'static,
    T::In<host::Storage>: Load,
    T::In<host::Dram>: Send + Sync + 'static,
{
    fn to_host(&self, device: Option<&mut Device>) -> Result<Arc<dyn ErasedAdapter>, Error> {
        Ok(Arc::new(Parameters::to_host(self, device)?))
    }

    fn to_device(&self, device: &mut Device) -> Result<Arc<dyn ErasedAdapter>, Error> {
        Ok(Arc::new(Parameters::to_device(self, device)?))
    }

    fn tree(&self) -> Result<&(dyn Any + Send + Sync), Error> {
        self.loaded()
            .map(|terms| &terms.0 as &(dyn Any + Send + Sync))
    }
}

/// A LoRA adapter in memory `X`, which requests of its model type run with once on a device.
pub struct Adapter<X = device::Dram> {
    backing: Arc<dyn ErasedAdapter>,
    _memory: PhantomData<fn() -> X>,
}

impl<X> Clone for Adapter<X> {
    fn clone(&self) -> Self {
        Self {
            backing: Arc::clone(&self.backing),
            _memory: PhantomData,
        }
    }
}

impl<X> fmt::Debug for Adapter<X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("Adapter")
            .field(&self._memory)
            .finish()
    }
}

impl<X> PartialEq for Adapter<X> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.backing, &other.backing)
    }
}

impl<X> Eq for Adapter<X> {}

impl Adapter<host::Storage> {
    /// The adapter tree `T` that `checkpoint` holds, once its LoRA config is one the terms serve.
    pub(super) fn stored<T>(checkpoint: &Checkpoint) -> Result<Self, Error>
    where
        T: Transfer<In<Dram> = T> + Send + Sync + 'static,
        T::In<host::Storage>: Load,
        T::In<host::Dram>: Send + Sync + 'static,
    {
        let _ = LoraConfig::try_from(checkpoint)?;
        Ok(Self {
            backing: Arc::new(Parameters::<Terms<T>>::new(checkpoint.clone(), ())),
            _memory: PhantomData,
        })
    }

    /// Stage this adapter's terms from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<Adapter<host::Dram>, Error> {
        Ok(Adapter {
            backing: self.backing.to_host(None)?,
            _memory: PhantomData,
        })
    }

    /// Load this adapter's terms from its checkpoint into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Adapter<device::Dram>, Error> {
        Ok(Adapter {
            backing: self.backing.to_device(device)?,
            _memory: PhantomData,
        })
    }
}

impl Adapter<host::Dram> {
    /// Upload this adapter's host-staged terms into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Adapter<device::Dram>, Error> {
        Ok(Adapter {
            backing: self.backing.to_device(device)?,
            _memory: PhantomData,
        })
    }
}

impl Adapter<device::Dram> {
    /// The loaded `tree` as an adapter, for tests that load no checkpoint.
    #[cfg(test)]
    pub(super) fn new<T>(tree: T) -> Self
    where
        T: Transfer<In<Dram> = T> + Send + Sync + 'static,
        T::In<host::Storage>: Load,
        T::In<host::Dram>: Send + Sync + 'static,
    {
        Self {
            backing: Arc::new(Parameters::placed(Terms(tree), ())),
            _memory: PhantomData,
        }
    }

    /// Download this adapter's terms into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Adapter<host::Dram>, Error> {
        Ok(Adapter {
            backing: self.backing.to_host(Some(device))?,
            _memory: PhantomData,
        })
    }

    /// The tree of a decoder whose adapters are `A`s; refused as an adapter of another model.
    pub(super) fn of<A: 'static>(&self) -> Result<&A, Error> {
        self.backing
            .tree()?
            .downcast_ref::<A>()
            .ok_or_else(|| Error::invalid("an adapter was loaded for another model"))
    }
}

/// The adapter tree of each slot of a call that runs `adapters`, a slot past them holding the
/// first; none when it runs none.
pub(super) fn held<A: 'static>(adapters: &[Adapter]) -> Result<Option<[&A; SLOTS]>, Error> {
    let trees = (adapters.iter().map(Adapter::of::<A>)).collect::<Result<Vec<_>, _>>()?;
    let first = trees.first().copied();
    Ok(first.map(|first| std::array::from_fn(|slot| trees.get(slot).copied().unwrap_or(first))))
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
        let words = Metadata::bf16_words(&values);
        let capacity = words.len();
        (words, capacity)
    })
}

/// The selections that [`selections`] packed, a slot's view of `K` rank columns each, which the
/// next of `views` hold.
pub(super) fn selected<R: AxisName, K: AxisName>(
    views: &mut impl Iterator<Item = HbmBuffer>,
) -> Result<[HbmTensor<bf16, m![1], m![R, K]>; SLOTS], Error> {
    let views = (0..SLOTS)
        .map(|_| Ok(alias(&viewed(views)?, ..)?))
        .collect::<Result<Vec<_>, Error>>()?;
    Ok(views
        .try_into()
        .unwrap_or_else(|_| unreachable!("a view a slot")))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use furiosa_opt_kernels::tensor::memory::{Memory, Patch, Visit};

    /// An adapter tree of no weights, told apart by its value.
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
