//! The LoRA adapters a decoder's calls run their requests with.
//!
//! - An adapter is a PEFT checkpoint loaded into HBM as the decoder's adapter tree
//!   (`Decoder::Adapter`). Nothing changes it, so a call reads it where it lies: a framework makes
//!   an adapter active by putting it in a slot of the list it calls with, without a copy.
//! - A call holds at most [`SLOTS`] adapters, and each slot's update runs on every row: a slot no
//!   request names reads another slot's adapter, its selection zero on every row.
//! - A slot's selection of the call's rows, one on the rows of the requests that name the slot and
//!   zero on every other, is staged with the call's operands, once for each rank width.
//! - A `Served` decoder loads and reads its adapters as an [`Adapter`], the tree's type erased:
//!   an adapter belongs to the decoder's type on a device, not to one load of it.

use crate::transfer::Transfer;
use crate::{Checkpoint, Hbm, Host, Load, LoadError, Storage};
use furiosa_opt_models::load::Context;
use furiosa_opt_models::modules::lora;
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_std::prelude::*;
use std::any::Any;
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::sync::Arc;

/// Adapters one call runs at most: a policy, as each adds its update to every adapted projection of
/// every row whether a row names it or not.
pub const SLOTS: usize = 2;

trait ServedAdapter: Send + Sync {
    fn load_host(&self, checkpoint: &Checkpoint) -> Result<Arc<dyn LoadedHostAdapter>, LoadError>;

    fn load_hbm(
        &self,
        checkpoint: &Checkpoint,
        device: &mut Device,
    ) -> Result<Arc<dyn LoadedHbmAdapter>, LoadError>;
}

trait LoadedHostAdapter: Send + Sync {
    fn to_hbm(&self, device: &mut Device) -> Result<Arc<dyn LoadedHbmAdapter>, LoadError>;
}

trait LoadedHbmAdapter: Send + Sync {
    fn as_any(&self) -> &(dyn Any + Send + Sync);

    fn to_host(&self, device: &mut Device) -> Result<Arc<dyn LoadedHostAdapter>, LoadError>;
}

struct StagedSource {
    served: Arc<dyn ServedAdapter>,
    checkpoint: Checkpoint,
}

enum AdapterBacking {
    Storage(Arc<StagedSource>),
    Host(Arc<dyn LoadedHostAdapter>),
    Hbm(Arc<dyn LoadedHbmAdapter>),
}

impl Clone for AdapterBacking {
    fn clone(&self) -> Self {
        match self {
            Self::Storage(source) => Self::Storage(Arc::clone(source)),
            Self::Host(loaded) => Self::Host(Arc::clone(loaded)),
            Self::Hbm(loaded) => Self::Hbm(Arc::clone(loaded)),
        }
    }
}

impl AdapterBacking {
    fn storage(&self) -> &StagedSource {
        match self {
            Self::Storage(source) => source.as_ref(),
            Self::Host(_) | Self::Hbm(_) => unreachable!("storage tier holds a checkpoint"),
        }
    }

    fn host(&self) -> &dyn LoadedHostAdapter {
        match self {
            Self::Host(loaded) => loaded.as_ref(),
            Self::Storage(_) | Self::Hbm(_) => unreachable!("host tier holds host weights"),
        }
    }

    fn hbm(&self) -> &dyn LoadedHbmAdapter {
        match self {
            Self::Hbm(loaded) => loaded.as_ref(),
            Self::Storage(_) | Self::Host(_) => unreachable!("HBM tier holds device weights"),
        }
    }

    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Storage(left), Self::Storage(right)) => Arc::ptr_eq(left, right),
            (Self::Host(left), Self::Host(right)) => Arc::ptr_eq(left, right),
            (Self::Hbm(left), Self::Hbm(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}

struct TypedServed<T, H>(PhantomData<fn() -> (T, H)>);

struct TypedHost<T, H> {
    tree: H,
    _hbm: PhantomData<fn() -> T>,
}

struct TypedHbm<T, H> {
    tree: T,
    _host: PhantomData<fn() -> H>,
}

struct OpaqueHbm<A>(A);

impl<T, H> ServedAdapter for TypedServed<T, H>
where
    T: Send + Sync + 'static + for<'h> Load<&'h H>,
    H: Send + Sync + 'static + for<'c> Load<&'c Checkpoint> + for<'h> Load<&'h T>,
{
    fn load_host(&self, checkpoint: &Checkpoint) -> Result<Arc<dyn LoadedHostAdapter>, LoadError> {
        let tree = lora::stage::<H>(checkpoint)?;
        Ok(Arc::new(TypedHost::<T, H> {
            tree,
            _hbm: PhantomData,
        }))
    }

    fn load_hbm(
        &self,
        checkpoint: &Checkpoint,
        device: &mut Device,
    ) -> Result<Arc<dyn LoadedHbmAdapter>, LoadError> {
        let tree = lora::load::<T, H>(checkpoint, device)?;
        Ok(Arc::new(TypedHbm::<T, H> {
            tree,
            _host: PhantomData,
        }))
    }
}

impl<T, H> LoadedHostAdapter for TypedHost<T, H>
where
    T: Send + Sync + 'static + for<'h> Load<&'h H>,
    H: Send + Sync + 'static + for<'h> Load<&'h T>,
{
    fn to_hbm(&self, device: &mut Device) -> Result<Arc<dyn LoadedHbmAdapter>, LoadError> {
        let tree = T::load(&mut Context::new(device), &self.tree)?;
        Ok(Arc::new(TypedHbm::<T, H> {
            tree,
            _host: PhantomData,
        }))
    }
}

impl<T, H> LoadedHbmAdapter for TypedHbm<T, H>
where
    T: Send + Sync + 'static + for<'h> Load<&'h H>,
    H: Send + Sync + 'static + for<'h> Load<&'h T>,
{
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        &self.tree
    }

    fn to_host(&self, device: &mut Device) -> Result<Arc<dyn LoadedHostAdapter>, LoadError> {
        let tree = H::load(&mut Context::new(device), &self.tree)?;
        Ok(Arc::new(TypedHost::<T, H> {
            tree,
            _hbm: PhantomData,
        }))
    }
}

impl<A: Send + Sync + 'static> LoadedHbmAdapter for OpaqueHbm<A> {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        &self.0
    }

    fn to_host(&self, _: &mut Device) -> Result<Arc<dyn LoadedHostAdapter>, LoadError> {
        Err(LoadError::Unsupported {
            name: "adapter".into(),
            reason: "adapter has no host transfer".into(),
        })
    }
}

/// A LoRA adapter parameterized by memory tier ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Adapter<M = Hbm> {
    backing: AdapterBacking,
    _tier: PhantomData<M>,
}

impl<M> Clone for Adapter<M> {
    fn clone(&self) -> Self {
        Self {
            backing: self.backing.clone(),
            _tier: PhantomData,
        }
    }
}

impl<M> fmt::Debug for Adapter<M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tier = match self.backing {
            AdapterBacking::Storage(_) => "Storage",
            AdapterBacking::Host(_) => "Host",
            AdapterBacking::Hbm(_) => "Hbm",
        };
        formatter.debug_tuple("Adapter").field(&tier).finish()
    }
}

impl<M> PartialEq for Adapter<M> {
    fn eq(&self, other: &Self) -> bool {
        self.backing.same(&other.backing)
    }
}

impl<M> Eq for Adapter<M> {}

/// Loads a PEFT LoRA checkpoint onto a device as an adapter of one decoder type.
pub type Loader = fn(&Checkpoint, &mut Device) -> Result<Adapter<Hbm>, LoadError>;

impl Adapter<Storage> {
    pub(super) fn open_typed<T, H>(checkpoint: &Checkpoint) -> Result<Self, LoadError>
    where
        T: Send + Sync + 'static + for<'h> Load<&'h H>,
        H: Send + Sync + 'static + for<'c> Load<&'c Checkpoint> + for<'h> Load<&'h T>,
    {
        let _ = lora::Config::try_from(checkpoint.config())?;
        Ok(Self {
            backing: AdapterBacking::Storage(Arc::new(StagedSource {
                served: Arc::new(TypedServed::<T, H>(PhantomData)),
                checkpoint: checkpoint.clone(),
            })),
            _tier: PhantomData,
        })
    }

    /// Stage this adapter's terms from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<Adapter<Host>, LoadError> {
        let source = self.backing.storage();
        let loaded = source.served.load_host(&source.checkpoint)?;
        Ok(Adapter {
            backing: AdapterBacking::Host(loaded),
            _tier: PhantomData,
        })
    }

    /// Load this adapter's terms from its checkpoint into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Adapter<Hbm>, LoadError> {
        let source = self.backing.storage();
        let loaded = source.served.load_hbm(&source.checkpoint, device)?;
        Ok(Adapter {
            backing: AdapterBacking::Hbm(loaded),
            _tier: PhantomData,
        })
    }
}

impl Adapter<Host> {
    /// Upload this adapter's host-staged terms into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Adapter<Hbm>, LoadError> {
        Transfer::transfer(self, device, Hbm)
    }
}

impl Transfer<Hbm> for Adapter<Host> {
    type Output = Adapter<Hbm>;
    type Error = LoadError;

    fn transfer(&self, device: &mut Device, _: Hbm) -> Result<Adapter<Hbm>, LoadError> {
        let loaded = self.backing.host().to_hbm(device)?;
        Ok(Adapter {
            backing: AdapterBacking::Hbm(loaded),
            _tier: PhantomData,
        })
    }
}

impl Adapter<Hbm> {
    /// Wraps a loaded model adapter tree for use in a [`super::Batch`] sequence.
    pub fn new<A: Send + Sync + 'static>(tree: A) -> Self {
        Self {
            backing: AdapterBacking::Hbm(Arc::new(OpaqueHbm(tree))),
            _tier: PhantomData,
        }
    }

    pub(super) fn from_typed<T, H>(tree: T) -> Self
    where
        T: Send + Sync + 'static + for<'h> Load<&'h H>,
        H: Send + Sync + 'static + for<'h> Load<&'h T>,
    {
        Self {
            backing: AdapterBacking::Hbm(Arc::new(TypedHbm::<T, H> {
                tree,
                _host: PhantomData,
            })),
            _tier: PhantomData,
        }
    }

    /// Download this adapter's HBM terms into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Adapter<Host>, LoadError> {
        Transfer::transfer(self, device, Host)
    }

    /// The tree of a decoder whose adapters are `A`s; refused as an adapter of another model.
    pub(super) fn of<A: 'static>(&self) -> io::Result<&A> {
        self.backing
            .hbm()
            .as_any()
            .downcast_ref::<A>()
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "an adapter was loaded for another model",
                )
            })
    }
}

impl Transfer<Host> for Adapter<Hbm> {
    type Output = Adapter<Host>;
    type Error = LoadError;

    fn transfer(&self, device: &mut Device, _: Host) -> Result<Adapter<Host>, LoadError> {
        let loaded = self.backing.hbm().to_host(device)?;
        Ok(Adapter {
            backing: AdapterBacking::Host(loaded),
            _tier: PhantomData,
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

    struct MockHost(u32);
    struct MockHbm(u32);

    impl<'c> Load<&'c Checkpoint> for MockHost {
        fn load(_: &mut Context<'_>, _: &'c Checkpoint) -> Result<Self, LoadError> {
            Ok(Self(7))
        }
    }

    impl<'h> Load<&'h MockHost> for MockHbm {
        fn load(_: &mut Context<'_>, from: &'h MockHost) -> Result<Self, LoadError> {
            Ok(Self(from.0))
        }
    }

    impl<'h> Load<&'h MockHbm> for MockHost {
        fn load(_: &mut Context<'_>, from: &'h MockHbm) -> Result<Self, LoadError> {
            Ok(Self(from.0))
        }
    }

    fn assert_send_sync<T: Send + Sync>() {}

    /// Three-tier adapters transition across `Storage`, `Host`, and `Hbm`, preserve handle
    /// identity under `PartialEq`, and refuse invalid configs or mismatched model downcasts.
    #[test]
    fn transitions_adapter_across_memory_tiers() -> io::Result<()> {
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
            Adapter::<Storage>::open_typed::<MockHbm, MockHost>(&invalid),
            Err(LoadError::Unsupported { name, .. }) if name == "adapter_config.json:r"
        ));

        let storage = Adapter::<Storage>::open_typed::<MockHbm, MockHost>(&valid).unwrap();
        assert_eq!(storage, storage.clone());
        let host = storage.to_host().unwrap();
        assert_eq!(host, host.clone());

        let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
        let hbm = host.to_hbm(&mut device).unwrap();
        assert_eq!(hbm.of::<MockHbm>()?.0, 7);
        assert_eq!(
            hbm.of::<u32>().err().unwrap().kind(),
            io::ErrorKind::InvalidInput
        );
        let roundtrip = hbm
            .to_host(&mut device)
            .unwrap()
            .to_hbm(&mut device)
            .unwrap();
        assert_eq!(roundtrip.of::<MockHbm>()?.0, 7);
        assert_ne!(hbm, roundtrip);

        let direct = storage.to_hbm(&mut device).unwrap();
        assert_eq!(direct.of::<MockHbm>()?.0, 7);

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
