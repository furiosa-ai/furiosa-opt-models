//! Models as trees of `Module`s: numerical operations, reusable module structures and sized model
//! definitions.

#![feature(register_tool)]
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(inherent_associated_types)]
#![feature(associated_type_defaults)]
#![feature(adt_const_params, unsized_const_params)]
#![feature(const_trait_impl, const_type_name)]
#![cfg_attr(test, feature(float_erf))]
#![register_tool(furiosa_opt)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(unreachable_pub)]

extern crate self as furiosa_opt_kernels;

mod error;
mod module;
pub use error::Error;
pub use module::Module;

/// Implements the common traits of a `PhantomData` marker for every parameter, where a derive
/// would bound each parameter by the trait.
macro_rules! marker {
    ([$($param:tt)*] $marker:ty) => {
        impl<$($param)*> Clone for $marker {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<$($param)*> Copy for $marker {}

        impl<$($param)*> ::core::fmt::Debug for $marker {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                f.write_str(::core::any::type_name::<Self>())
            }
        }

        impl<$($param)*> Default for $marker {
            fn default() -> Self {
                Self(::core::marker::PhantomData)
            }
        }

        impl<$($param)*> PartialEq for $marker {
            fn eq(&self, _: &Self) -> bool {
                true
            }
        }

        impl<$($param)*> Eq for $marker {}
    };
}

pub mod models;
#[doc(hidden)]
pub mod modules;
#[doc(hidden)]
pub mod ops;
pub(crate) mod schedule;
pub mod tensor;

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod tests {
    use std::fs::OpenOptions;
    use std::thread;
    use std::time::{Duration, Instant};

    use furiosa_opt_std::prelude::{Device, DeviceError, Error, Topology};

    #[cfg(test)]
    use crate::Module;
    #[cfg(test)]
    use furiosa_opt_std::prelude::{DeviceSend, device};
    #[cfg(test)]
    use furiosa_opt_std::runtime::DeviceOutput;
    #[cfg(test)]
    use tokio::sync::Mutex;

    const GATE: &str = "furiosa-rngd-gate.lock";
    const POLL: Duration = Duration::from_millis(50);
    const TIMEOUT: Duration = Duration::from_secs(600);

    /// Opens a device of `topology`, queueing behind a host lock until enough chips are free.
    pub fn open(topology: Topology) -> Device {
        let gate_path = std::env::temp_dir().join(GATE);
        let gate = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&gate_path)
            .unwrap_or_else(|error| panic!("opening {}: {error}", gate_path.display()));
        gate.lock()
            .unwrap_or_else(|error| panic!("locking {}: {error}", gate_path.display()));
        let start = Instant::now();
        loop {
            match Device::new(topology) {
                Ok(device) => return device,
                Err(Error::Device(DeviceError::Reserved(_))) => {
                    if start.elapsed() >= TIMEOUT {
                        panic!("timed out after {TIMEOUT:?} waiting for {topology:?}");
                    }
                    thread::sleep(POLL);
                }
                Err(error) => panic!("opening {topology:?}: {error}"),
            }
        }
    }

    // Device tests share one chip, so they run one at a time.
    #[cfg(test)]
    pub(crate) static DEVICE: Mutex<()> = Mutex::const_new(());

    /// Runs a module on one chip, on the arguments a test launches it with.
    #[cfg(test)]
    #[device(chip = 1)]
    pub(crate) fn forward<M, Args, O>(device: &mut Device, module: &M, args: Args) -> O
    where
        M: DeviceSend + Module<Args, Output = O>,
        Args: DeviceSend,
        O: DeviceOutput,
    {
        module.forward(device, args)
    }
}
