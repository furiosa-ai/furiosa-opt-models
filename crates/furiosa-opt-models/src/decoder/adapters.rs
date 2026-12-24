//! The LoRA adapters a decoder's calls run their requests with.
//!
//! - An adapter is a PEFT checkpoint loaded into HBM as the decoder's adapter tree
//!   (`Decoder::Adapter`). Nothing changes it, so a call reads it where it lies: a framework makes
//!   an adapter active by putting it in a slot of the list it calls with, without a copy.
//! - A call holds at most [`SLOTS`] adapters, and each slot's update runs on every row: a slot no
//!   request names reads another slot's adapter, its selection zero on every row.
//! - A slot's selection of the call's rows, one on the rows of the requests that name the slot and
//!   zero on every other, is staged with the call's operands, once for each rank width.
//! - A decoder backend loads and reads its adapters as an [`Adapter`], the tree's type erased:
//!   an adapter belongs to the decoder's type on a device, not to one load of it.

use crate::Hbm;
use crate::checkpoint::{self, Checkpoint, Load, LoadError, Tree};
use crate::tensor::{Dtype, Host, Storage, alias};
use furiosa_opt_kernels::modules::lora::RANK;
use furiosa_opt_std::prelude::*;
use serde_json::Value;
use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::sync::Arc;

/// Adapters one call runs at most: a policy, as each adds its update to every adapted projection of
/// every row whether a row names it or not.
pub const SLOTS: usize = 2;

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

impl TryFrom<&Value> for LoraConfig {
    type Error = LoadError;

    fn try_from(config: &Value) -> Result<Self, LoadError> {
        let name = |field: &str| format!("adapter_config.json:{field}");
        let invalid = |field: &str, reason: String| LoadError::InvalidData {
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
            return Err(LoadError::Unsupported {
                name: name(field),
                reason: format!("it adds {adds}, which no term holds"),
            });
        }
        let rank = (config.get("r").and_then(Value::as_u64))
            .filter(|&rank| rank > 0)
            .ok_or_else(|| invalid("r", "not a positive integer".into()))?
            as usize;
        if rank > RANK {
            return Err(LoadError::Unsupported {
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

fn scaled(checkpoint: &Checkpoint) -> Result<Checkpoint, LoadError> {
    let LoraConfig { rank, scale } = LoraConfig::try_from(checkpoint.config())?;
    let factor = |name: &str| {
        FACTORS.iter().enumerate().find_map(|(at, factor)| {
            let module = name.strip_suffix(factor)?.strip_suffix('.')?;
            Some((module.to_string(), at))
        })
    };
    let mut pairs: BTreeMap<String, [bool; 2]> = BTreeMap::new();
    for (module, at) in checkpoint.names().iter().filter_map(|name| factor(name)) {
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
        return Err(LoadError::missing(missing));
    }
    let mut out = Checkpoint::default();
    for name in checkpoint.names() {
        let view = checkpoint.get(&name).expect("a name the checkpoint lists");
        let (dtype, data) = match factor(&name) {
            None => (view.dtype(), view.data().to_vec()),
            Some((_, at)) => {
                let invalid = |reason: String| LoadError::InvalidData {
                    name: name.clone(),
                    reason,
                };
                let shape = view.shape();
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
                let dtype = view.dtype();
                let values = Checkpoint::floats(&view)
                    .ok_or_else(|| invalid(format!("stored as {dtype:?}, not a float")))?;
                let times = if at == 1 { scale } else { 1.0 };
                let bytes = values
                    .into_iter()
                    .flat_map(|value| (times * value).to_le_bytes());
                (Dtype::F32, bytes.collect())
            }
        };
        out.insert(&name, dtype, view.shape(), data)
            .expect("each name once, its bytes filling its shape");
    }
    Ok(out)
}

pub(super) fn load_hbm<T>(checkpoint: &Checkpoint, device: &mut Device) -> Result<T, LoadError>
where
    T: Tree<In<Hbm> = T>,
    T::In<Storage>: Load,
{
    let source = scaled(checkpoint)?;
    let staged = checkpoint::load::<T::In<Storage>>(&source)?;
    checkpoint::to_hbm::<T>(&staged, device)
}

trait ErasedAdapter: Send + Sync {
    fn memory(&self) -> &'static str;

    fn load_host(&self) -> Result<Arc<dyn ErasedAdapter>, LoadError>;

    fn load_hbm(&self, device: &mut Device) -> Result<Arc<dyn ErasedAdapter>, LoadError>;

    fn to_hbm(&self, device: &mut Device) -> Result<Arc<dyn ErasedAdapter>, LoadError>;

    fn to_host(&self, device: &mut Device) -> Result<Arc<dyn ErasedAdapter>, LoadError>;

    fn as_any(&self) -> &(dyn Any + Send + Sync);
}

enum AdapterState<T: Tree> {
    Storage(Checkpoint),
    Host(T::In<Host>),
    Hbm(T),
}

struct TypedAdapter<T: Tree>(AdapterState<T>);

struct OpaqueHbm<A>(A);

impl<T> ErasedAdapter for TypedAdapter<T>
where
    T: Tree<In<Hbm> = T> + Send + Sync + 'static,
    T::In<Storage>: Load,
    T::In<Host>: Send + Sync + 'static,
{
    fn memory(&self) -> &'static str {
        match &self.0 {
            AdapterState::Storage(_) => "Storage",
            AdapterState::Host(_) => "Host",
            AdapterState::Hbm(_) => "Hbm",
        }
    }

    fn load_host(&self) -> Result<Arc<dyn ErasedAdapter>, LoadError> {
        let AdapterState::Storage(checkpoint) = &self.0 else {
            unreachable!("storage memory holds a checkpoint");
        };
        let source = scaled(checkpoint)?;
        let staged = checkpoint::load::<T::In<Storage>>(&source)?;
        let tree = checkpoint::to_host::<T>(&staged)?;
        Ok(Arc::new(Self(AdapterState::Host(tree))))
    }

    fn load_hbm(&self, device: &mut Device) -> Result<Arc<dyn ErasedAdapter>, LoadError> {
        let AdapterState::Storage(checkpoint) = &self.0 else {
            unreachable!("storage memory holds a checkpoint");
        };
        let tree = load_hbm::<T>(checkpoint, device)?;
        Ok(Arc::new(Self(AdapterState::Hbm(tree))))
    }

    fn to_hbm(&self, device: &mut Device) -> Result<Arc<dyn ErasedAdapter>, LoadError> {
        let AdapterState::Host(tree) = &self.0 else {
            unreachable!("host memory holds host weights");
        };
        let tree = checkpoint::upload::<T>(tree, device)?;
        Ok(Arc::new(Self(AdapterState::Hbm(tree))))
    }

    fn to_host(&self, device: &mut Device) -> Result<Arc<dyn ErasedAdapter>, LoadError> {
        let AdapterState::Hbm(tree) = &self.0 else {
            unreachable!("HBM memory holds device weights");
        };
        let tree = checkpoint::download::<T>(tree, device)?;
        Ok(Arc::new(Self(AdapterState::Host(tree))))
    }

    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        let AdapterState::Hbm(tree) = &self.0 else {
            unreachable!("HBM memory holds device weights");
        };
        tree
    }
}

impl<A: Send + Sync + 'static> ErasedAdapter for OpaqueHbm<A> {
    fn memory(&self) -> &'static str {
        "Hbm"
    }

    fn load_host(&self) -> Result<Arc<dyn ErasedAdapter>, LoadError> {
        unreachable!("storage memory holds a checkpoint")
    }

    fn load_hbm(&self, _: &mut Device) -> Result<Arc<dyn ErasedAdapter>, LoadError> {
        unreachable!("storage memory holds a checkpoint")
    }

    fn to_hbm(&self, _: &mut Device) -> Result<Arc<dyn ErasedAdapter>, LoadError> {
        unreachable!("host memory holds host weights")
    }

    fn to_host(&self, _: &mut Device) -> Result<Arc<dyn ErasedAdapter>, LoadError> {
        Err(LoadError::Unsupported {
            name: "adapter".into(),
            reason: "adapter has no host transfer".into(),
        })
    }

    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        &self.0
    }
}

/// A LoRA adapter parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Adapter<M = Hbm> {
    backing: Arc<dyn ErasedAdapter>,
    _memory: PhantomData<fn() -> M>,
}

impl<M> Clone for Adapter<M> {
    fn clone(&self) -> Self {
        Self {
            backing: Arc::clone(&self.backing),
            _memory: PhantomData,
        }
    }
}

impl<M> fmt::Debug for Adapter<M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("Adapter")
            .field(&self.backing.memory())
            .finish()
    }
}

impl<M> PartialEq for Adapter<M> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.backing, &other.backing)
    }
}

impl<M> Eq for Adapter<M> {}

/// Loads a PEFT LoRA checkpoint onto a device as an adapter of one decoder type.
pub type Loader = fn(&Checkpoint, &mut Device) -> Result<Adapter<Hbm>, LoadError>;

impl Adapter<Storage> {
    pub(super) fn open_typed<T>(checkpoint: &Checkpoint) -> Result<Self, LoadError>
    where
        T: Tree<In<Hbm> = T> + Send + Sync + 'static,
        T::In<Storage>: Load,
        T::In<Host>: Send + Sync + 'static,
    {
        let _ = LoraConfig::try_from(checkpoint.config())?;
        Ok(Self {
            backing: Arc::new(TypedAdapter::<T>(AdapterState::Storage(checkpoint.clone()))),
            _memory: PhantomData,
        })
    }

    /// Stage this adapter's terms from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<Adapter<Host>, LoadError> {
        Ok(Adapter {
            backing: self.backing.load_host()?,
            _memory: PhantomData,
        })
    }

    /// Load this adapter's terms from its checkpoint into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Adapter<Hbm>, LoadError> {
        Ok(Adapter {
            backing: self.backing.load_hbm(device)?,
            _memory: PhantomData,
        })
    }
}

impl Adapter<Host> {
    /// Upload this adapter's host-staged terms into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Adapter<Hbm>, LoadError> {
        Ok(Adapter {
            backing: self.backing.to_hbm(device)?,
            _memory: PhantomData,
        })
    }
}

impl Adapter<Hbm> {
    /// Wraps a loaded model adapter tree for use in a [`super::Batch`] sequence.
    pub fn new<A: Send + Sync + 'static>(tree: A) -> Self {
        Self {
            backing: Arc::new(OpaqueHbm(tree)),
            _memory: PhantomData,
        }
    }

    pub(super) fn from_typed<T>(tree: T) -> Self
    where
        T: Tree<In<Hbm> = T> + Send + Sync + 'static,
        T::In<Storage>: Load,
        T::In<Host>: Send + Sync + 'static,
    {
        Self {
            backing: Arc::new(TypedAdapter::<T>(AdapterState::Hbm(tree))),
            _memory: PhantomData,
        }
    }

    /// Download this adapter's HBM terms into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Adapter<Host>, LoadError> {
        Ok(Adapter {
            backing: self.backing.to_host(device)?,
            _memory: PhantomData,
        })
    }

    /// The tree of a decoder whose adapters are `A`s; refused as an adapter of another model.
    pub(super) fn of<A: 'static>(&self) -> io::Result<&A> {
        self.backing.as_any().downcast_ref::<A>().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "an adapter was loaded for another model",
            )
        })
    }
}

/// The adapters of a call that `Plan::new` checked, bound to the call: the adapter of each slot,
/// a slot the caller left empty holding the first adapter it holds, and each call row's slot.
pub struct Binding<'a, A> {
    held: [&'a A; SLOTS],
    rows: Vec<Option<usize>>,
}

impl<'a, A> Binding<'a, A> {
    /// The caller's list `adapters` bound to `rows`, the slot of each call row's adapter; none
    /// when the list holds no adapter or no row runs with one.
    pub(super) fn new(adapters: &[Option<&'a A>], rows: Vec<Option<usize>>) -> Option<Self> {
        let first = adapters.iter().flatten().next().copied()?;
        let held =
            std::array::from_fn(|slot| adapters.get(slot).copied().flatten().unwrap_or(first));
        rows.iter()
            .any(Option::is_some)
            .then_some(Self { held, rows })
    }

    /// The adapter of each slot.
    pub fn held(&self) -> [&'a A; SLOTS] {
        self.held
    }

    /// Each slot's selection of the call's rows as `[R, K]` BF16 values in I32 words: a row's `K`
    /// values are one when it runs with the slot's adapter and zero otherwise, and the rows past
    /// the call's are zero.
    pub fn selections<R: AxisName, K: AxisName>(&self) -> [(Vec<i32>, usize); SLOTS] {
        const { assert!((R::SIZE * K::SIZE).is_multiple_of(2)) };
        std::array::from_fn(|slot| {
            let values: Vec<bf16> = (0..R::SIZE)
                .flat_map(|row| {
                    let selected = self.rows.get(row).copied().flatten() == Some(slot);
                    std::iter::repeat_n(bf16::from_f32(f32::from(u8::from(selected))), K::SIZE)
                })
                .collect();
            let words: Vec<i32> = (values.as_chunks::<2>().0.iter())
                .map(|[low, high]| i32::from(low.to_bits()) | (i32::from(high.to_bits()) << 16))
                .collect();
            let capacity = words.len();
            (words, capacity)
        })
    }
}

/// The selections `Binding::selections` staged, a slot's view of `K` rank columns each, as the
/// call's next read arrays `next` gives them.
pub(super) fn selected<R: AxisName, K: AxisName>(
    mut next: impl FnMut() -> io::Result<HbmBuffer>,
) -> io::Result<[HbmTensor<bf16, m![1], m![R, K]>; SLOTS]> {
    let views = (0..SLOTS)
        .map(|_| alias(&next()?, ..))
        .collect::<io::Result<Vec<_>>>()?;
    Ok(views
        .try_into()
        .unwrap_or_else(|_| unreachable!("a view a slot")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{LeafOp, Loader as CheckpointLoader, OverwriteOp, Path, ZipOp};
    use furiosa_opt_kernels::tensor::memory::Memory;

    struct MockTree(u32);

    impl Load for MockTree {
        fn load(_: &mut CheckpointLoader<'_>) -> Result<Self, LoadError> {
            Ok(Self(7))
        }
    }

    impl Tree for MockTree {
        type In<X: Memory> = Self;

        fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
            from: &'a Self,
            _: &mut O,
            _: &mut Path,
        ) -> Result<Self, LoadError> {
            Ok(Self(from.0))
        }

        fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
            base: &'a Self,
            _: &'a Self,
            _: &mut O,
            _: &mut Path,
        ) -> Result<Self, LoadError> {
            Ok(Self(base.0))
        }

        fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
            _: &mut Self,
            _: &'a Self,
            _: &mut O,
            _: &mut Path,
        ) -> Result<(), LoadError> {
            Ok(())
        }
    }

    fn assert_send_sync<T: Send + Sync>() {}

    /// Adapters transition across `Storage`, `Host`, and `Hbm`, preserve handle
    /// identity under `PartialEq`, and refuse invalid configs or mismatched model downcasts.
    #[test]
    fn transitions_adapter_across_memories() -> io::Result<()> {
        assert_send_sync::<Adapter<Storage>>();
        assert_send_sync::<Adapter<Host>>();
        assert_send_sync::<Adapter<Hbm>>();

        let empty = tempfile::tempdir().unwrap();
        let valid = Checkpoint::new(
            empty.path(),
            Some(serde_json::json!({
                "peft_type": "LORA",
                "r": 4,
                "lora_alpha": 8,
            })),
        )
        .unwrap();
        let invalid = Checkpoint::new(
            empty.path(),
            Some(serde_json::json!({
                "peft_type": "LORA",
                "r": 64,
                "lora_alpha": 8,
            })),
        )
        .unwrap();
        assert!(matches!(
            Adapter::<Storage>::open_typed::<MockTree>(&invalid),
            Err(LoadError::Unsupported { name, .. }) if name == "adapter_config.json:r"
        ));

        let storage = Adapter::<Storage>::open_typed::<MockTree>(&valid).unwrap();
        assert_eq!(storage, storage.clone());
        let host = storage.to_host().unwrap();
        assert_eq!(host, host.clone());

        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let hbm = host.to_hbm(&mut device).unwrap();
        assert_eq!(hbm.of::<MockTree>()?.0, 7);
        assert_eq!(
            hbm.of::<u32>().err().unwrap().kind(),
            io::ErrorKind::InvalidInput
        );
        let roundtrip = hbm
            .to_host(&mut device)
            .unwrap()
            .to_hbm(&mut device)
            .unwrap();
        assert_eq!(roundtrip.of::<MockTree>()?.0, 7);
        assert_ne!(hbm, roundtrip);

        let direct = storage.to_hbm(&mut device).unwrap();
        assert_eq!(direct.of::<MockTree>()?.0, 7);

        let opaque = Adapter::new(42u32);
        assert_eq!(opaque, opaque.clone());
        assert_ne!(opaque, Adapter::new(42u32));
        assert_eq!(*opaque.of::<u32>()?, 42);
        assert!(matches!(
            opaque.to_host(&mut device),
            Err(LoadError::Unsupported { name, .. }) if name == "adapter"
        ));
        Ok(())
    }
}
