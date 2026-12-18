//! The LoRA adapters a decoder's calls run their requests with.
//!
//! - An adapter is a PEFT checkpoint prepared on host as the decoder's adapter, then written into
//!   a reusable device slot in HBM (`Decoder::Adapter`); later loads replace the slot's contents.
//! - A write holds the device lock used by calls: a call already submitted reads the previous
//!   contents, and a call submitted after the write reads the replacement.
//! - `Served` erases an adapter's payload type at its object-safe boundary. Typed `Adapter<A>`
//!   handles retain the decoder marker `A`, and the loader checks the erased payload before use.

use crate::{Checkpoint, Load, LoadError};
use furiosa_opt_models::load::Context;
use furiosa_opt_std::prelude::*;
use std::any::Any;
use std::io;
use std::marker::PhantomData;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Readiness {
    Ready,
    Invalid,
}

/// An adapter tree in HBM, its concrete type erased and tied to its decoder type.
pub struct Adapter<A = ()> {
    storage: AdapterStorage,
    adapter_type: PhantomData<fn() -> A>,
}

struct AdapterStorage {
    tree: Box<dyn Any + Send + Sync>,
    readiness: Readiness,
}

/// A staged adapter tree on host, its concrete type erased and tied to its decoder type.
pub struct HostAdapter<A = ()> {
    storage: HostAdapterStorage,
    adapter_type: PhantomData<fn() -> A>,
}

struct HostAdapterStorage(Box<dyn Any + Send + Sync>);

/// Builds host adapters and reusable HBM storage for a decoder's adapter tree. `A` labels the
/// decoder type in Rust registrations and typed host/device handles; their payloads are erased.
/// Initial storage consumes its staged tree, while updates borrow it. `Served` erases the handle
/// marker at its object-safe boundary.
pub struct Loader<A = ()> {
    host: fn(&Checkpoint) -> Result<HostAdapterStorage, LoadError>,
    prepare: Option<fn(&Checkpoint) -> Result<Checkpoint, LoadError>>,
    adapter: fn(&mut Device) -> Result<AdapterStorage, LoadError>,
    load: fn(&mut AdapterStorage, &HostAdapterStorage, &mut Device) -> io::Result<()>,
    adapter_type: PhantomData<fn() -> A>,
}

impl<A> Copy for Loader<A> {}

impl<A> Clone for Loader<A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A> Loader<A> {
    /// A loader for the decoder tree `A` in HBM and its staged form `H` on host, for a decoder
    /// implementation in this crate or one downstream.
    ///
    /// The loader and returned handle types retain the decoder marker:
    ///
    /// ```compile_fail
    /// use furiosa_opt_engine::{decoder::Loader, Hbm};
    /// use furiosa_opt_models::models::decoder::attention::qwen3;
    /// use furiosa_opt_models::modules::lora::Staged;
    ///
    /// type Base = qwen3::Adapter<qwen3::Size<"0.6B">, Hbm>;
    /// type Other = qwen3::Adapter<qwen3::Size<"1.7B">, Hbm>;
    /// type OtherHost = qwen3::Adapter<qwen3::Size<"1.7B">, Staged>;
    ///
    /// let _: Loader<Base> = Loader::<Other>::of::<OtherHost>();
    /// ```
    ///
    /// Typed adapter handles also prevent passing a staged value or slot from another decoder:
    ///
    /// ```compile_fail
    /// use furiosa_opt_engine::{decoder::Loader, Hbm};
    /// use furiosa_opt_models::models::decoder::attention::qwen3;
    /// use furiosa_opt_models::modules::lora::Staged;
    ///
    /// type Base = qwen3::Adapter<qwen3::Size<"0.6B">, Hbm>;
    /// type Other = qwen3::Adapter<qwen3::Size<"1.7B">, Hbm>;
    /// type BaseHost = qwen3::Adapter<qwen3::Size<"0.6B">, Staged>;
    /// type OtherHost = qwen3::Adapter<qwen3::Size<"1.7B">, Staged>;
    ///
    /// fn mismatch(
    ///     base: Loader<Base>,
    ///     other: Loader<Other>,
    ///     checkpoint: &furiosa_opt_engine::Checkpoint,
    ///     device: &mut furiosa_opt_std::prelude::Device,
    /// ) {
    ///     let host = other.stage(checkpoint).unwrap();
    ///     let mut slot = base.alloc(device).unwrap();
    ///     base.load(&mut slot, &host, device).unwrap();
    /// }
    /// ```
    pub const fn of<H>() -> Self
    where
        A: Send + Sync + 'static + Load<H> + for<'h> Load<&'h H>,
        H: Send + Sync + 'static + for<'c> Load<&'c Checkpoint>,
        for<'a> &'a mut A: Load<(&'a mut A, &'a H)>,
    {
        Self {
            host: |checkpoint| {
                Ok(HostAdapterStorage::new(H::load(
                    &mut Context::new(None),
                    checkpoint,
                )?))
            },
            prepare: None,
            adapter: |device| {
                let empty = H::load(&mut Context::new(None), &Checkpoint::default())?;
                Ok(AdapterStorage::new(A::load(
                    &mut Context::new(device),
                    empty,
                )?))
            },
            load: |into, host, device| {
                // Check both erased model types before starting any device transfer.
                load_into::<A, H>(into, host, |into, host| {
                    <&mut A as Load<(&mut A, &H)>>::load(&mut Context::new(device), (into, host))
                        .map(|_| ())
                        .map_err(io::Error::other)
                })
            },
            adapter_type: PhantomData,
        }
    }

    /// A loader that applies model-owned checkpoint preparation when staging a host adapter. The
    /// default [`Loader::of`] stages the original checkpoint without a transformation.
    pub const fn of_with<H>(prepare: fn(&Checkpoint) -> Result<Checkpoint, LoadError>) -> Self
    where
        A: Send + Sync + 'static + Load<H> + for<'h> Load<&'h H>,
        H: Send + Sync + 'static + for<'c> Load<&'c Checkpoint>,
        for<'a> &'a mut A: Load<(&'a mut A, &'a H)>,
    {
        Self {
            prepare: Some(prepare),
            ..Self::of::<H>()
        }
    }

    /// Erase the decoder adapter type at the `Served` trait-object boundary.
    pub(super) fn erase(self) -> Loader<()> {
        Loader {
            host: self.host,
            prepare: self.prepare,
            adapter: self.adapter,
            load: self.load,
            adapter_type: PhantomData,
        }
    }

    /// Stage a checkpoint as a host adapter; this does not access a device.
    pub fn stage(&self, checkpoint: &Checkpoint) -> Result<HostAdapter<A>, LoadError> {
        let prepared = self
            .prepare
            .map(|prepare| prepare(checkpoint))
            .transpose()?;
        let checkpoint = prepared.as_ref().unwrap_or(checkpoint);
        Ok(HostAdapter {
            storage: (self.host)(checkpoint)?,
            adapter_type: PhantomData,
        })
    }

    /// Allocate one empty adapter tree in HBM.
    pub fn alloc(&self, device: &mut Device) -> Result<Adapter<A>, LoadError> {
        Ok(Adapter {
            storage: (self.adapter)(device)?,
            adapter_type: PhantomData,
        })
    }

    /// Write a host adapter into an existing tree, retaining its HBM allocations.
    /// A failed transfer leaves `into` unusable by calls until a later load succeeds.
    pub fn load(
        &self,
        into: &mut Adapter<A>,
        host: &HostAdapter<A>,
        device: &mut Device,
    ) -> io::Result<()> {
        (self.load)(&mut into.storage, &host.storage, device)
    }
}

impl<A> Adapter<A> {
    /// The tree of this decoder's adapter type, if its payload is ready to use.
    pub(super) fn of<T: 'static>(&self) -> io::Result<&T> {
        self.storage.of::<T>()
    }
}

impl AdapterStorage {
    fn new<A: Send + Sync + 'static>(tree: A) -> Self {
        Self {
            tree: Box::new(tree),
            readiness: Readiness::Ready,
        }
    }

    /// The tree of a decoder whose adapters are `A`s; refused as an adapter of another model.
    pub(super) fn of<A: 'static>(&self) -> io::Result<&A> {
        match self.readiness {
            Readiness::Ready => {}
            Readiness::Invalid => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "adapter contents are invalid after a failed load",
                ));
            }
        }
        self.tree.downcast_ref::<A>().ok_or_else(Self::foreign)
    }

    fn of_mut<A: 'static>(&mut self) -> io::Result<(&mut A, &mut Readiness)> {
        let Self { tree, readiness } = self;
        let tree = tree.downcast_mut::<A>().ok_or_else(Self::foreign)?;
        Ok((tree, readiness))
    }

    fn update<A: 'static>(
        &mut self,
        update: impl FnOnce(&mut A) -> io::Result<()>,
    ) -> io::Result<()> {
        let (tree, readiness) = self.of_mut::<A>()?;
        *readiness = Readiness::Invalid;
        match update(tree) {
            Ok(()) => {
                *readiness = Readiness::Ready;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    fn foreign() -> io::Error {
        io::Error::new(io::ErrorKind::InvalidInput, "adapter is of another model")
    }
}

impl HostAdapterStorage {
    fn new<A: Send + Sync + 'static>(tree: A) -> Self {
        Self(Box::new(tree))
    }

    fn of<A: 'static>(&self) -> io::Result<&A> {
        self.0.downcast_ref::<A>().ok_or_else(Self::foreign)
    }

    fn foreign() -> io::Error {
        io::Error::new(io::ErrorKind::InvalidInput, "adapter is of another model")
    }
}

fn load_into<T: 'static, H: 'static>(
    into: &mut AdapterStorage,
    host: &HostAdapterStorage,
    load: impl FnOnce(&mut T, &H) -> io::Result<()>,
) -> io::Result<()> {
    let host = host.of::<H>()?;
    into.update::<T>(|into| load(into, host))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loader_refuses_partial_adapter_until_reload_succeeds() {
        struct Host(u8);

        let mut adapter = AdapterStorage::new(3_u8);
        let host = HostAdapterStorage::new(Host(7));
        assert_eq!(adapter.readiness, Readiness::Ready);
        assert_eq!(*adapter.of::<u8>().unwrap(), 3);

        let error = load_into::<u8, Host>(&mut adapter, &host, |value, _host| {
            *value = 9;
            Err(io::Error::other("device write failed"))
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "device write failed");
        assert_eq!(adapter.readiness, Readiness::Invalid);
        assert_eq!(
            adapter.of::<u8>().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        load_into::<u8, Host>(&mut adapter, &host, |value, Host(host)| {
            *value = *host;
            Ok(())
        })
        .unwrap();
        assert_eq!(adapter.readiness, Readiness::Ready);
        assert_eq!(*adapter.of::<u8>().unwrap(), 7);
    }

    #[test]
    fn loader_type_mismatch_does_not_invalidate_an_adapter() {
        struct Host;
        struct OtherHost;

        let mut adapter = AdapterStorage::new(3_u8);
        let host = HostAdapterStorage::new(Host);
        assert_eq!(
            load_into::<u8, OtherHost>(&mut adapter, &host, |_, _| Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(*adapter.of::<u8>().unwrap(), 3);

        let other = HostAdapterStorage::new(OtherHost);
        assert_eq!(
            load_into::<u16, OtherHost>(&mut adapter, &other, |_, _| Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(*adapter.of::<u8>().unwrap(), 3);
    }
}
