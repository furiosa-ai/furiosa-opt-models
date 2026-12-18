//! Models as trees of `Module`s: numerical operations, reusable module structures and sized model
//! definitions.

#![feature(register_tool)]
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(inherent_associated_types)]
#![feature(trait_alias)]
#![feature(associated_type_defaults)]
#![feature(adt_const_params, unsized_const_params)]
#![feature(const_trait_impl)]
#![feature(negative_impls, with_negative_coherence)]
#![cfg_attr(test, feature(float_erf))]
#![register_tool(furiosa_opt)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(unreachable_pub)]

extern crate self as furiosa_opt_models;

pub mod encoder;
pub mod load;
mod module;
pub use module::{Begin, Module, Op};
pub(crate) use modules::generic::Order;
pub use modules::generic::{
    Branch, Each, First, Fork, Identity, Interleave, Layers, Repeat, Rolled, Sequential, Then,
    Unrolled,
};
pub(crate) use modules::generic::{Collection, Either};

pub mod models;
pub mod modules;
pub mod ops;
pub mod schedule;
pub mod specialize;
pub mod tensor;

#[cfg(any(test, feature = "test-support"))]
pub mod tests {
    use std::fs::{File, OpenOptions};
    use std::thread;
    use std::time::{Duration, Instant};

    use furiosa_opt_std::prelude::{Device, DeviceError, Error, Placement, Topology};

    #[cfg(test)]
    use crate::Module;
    #[cfg(test)]
    use furiosa_opt_std::prelude::{DeviceSend, device};
    #[cfg(test)]
    use furiosa_opt_std::runtime::DeviceOutput;
    #[cfg(test)]
    use std::path::PathBuf;
    #[cfg(test)]
    use std::process::{Command, Stdio};
    #[cfg(test)]
    use tokio::sync::Mutex;

    const GATE: &str = "/tmp/furiosa-rngd-gate.lock";
    const POLL: Duration = Duration::from_millis(50);
    const TIMEOUT: Duration = Duration::from_secs(600);

    /// Holds the shared device-opening gate until the caller has opened its devices.
    #[must_use]
    pub struct ReservationGuard {
        _gate: File,
    }

    fn reservation_gate() -> ReservationGuard {
        let gate = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(GATE)
            .unwrap_or_else(|error| panic!("opening {GATE}: {error}"));
        gate.lock()
            .unwrap_or_else(|error| panic!("locking {GATE}: {error}"));
        ReservationGuard { _gate: gate }
    }

    /// Waits for all exact placements while holding the shared device-opening gate.
    ///
    /// Probe reservations are released before returning. Keep the guard alive until
    /// the caller has opened every placement; other users of this gate cannot race
    /// that handoff. The gate does not coordinate processes that bypass this helper.
    pub fn wait_for_placements(placements: &[Placement]) -> ReservationGuard {
        let guard = reservation_gate();
        let start = Instant::now();
        loop {
            let mut devices = Vec::with_capacity(placements.len());
            for placement in placements {
                match Device::new(placement.clone()) {
                    Ok(device) => devices.push(device),
                    Err(Error::Device(DeviceError::Reserved(_))) => break,
                    Err(error) => panic!("opening {placement:?}: {error}"),
                }
            }
            if devices.len() == placements.len() {
                return guard;
            }
            drop(devices);
            if start.elapsed() >= TIMEOUT {
                panic!("timed out after {TIMEOUT:?} waiting for {placements:?}");
            }
            thread::sleep(POLL);
        }
    }

    /// Opens a device of `topology`, queueing behind a host lock until enough chips are free.
    pub fn open(topology: Topology) -> Device {
        let _guard = reservation_gate();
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

    /// Runs a module on one chip, on the env, state and input a test launches it with.
    #[cfg(test)]
    #[device(chip = 1)]
    pub(crate) fn forward<M, I, E, S, O>(
        device: &mut Device,
        module: &M,
        env: E,
        state: S,
        input: I,
    ) -> O
    where
        M: DeviceSend + Module<I, E, S, Output = O>,
        I: DeviceSend,
        E: DeviceSend,
        S: DeviceSend,
        O: DeviceOutput,
    {
        module.forward(device, env, state, input)
    }

    /// `forward` on four chips.
    #[cfg(test)]
    #[device(chip = 4)]
    pub(crate) fn four<M, I, E, S, O>(
        device: &mut Device,
        module: &M,
        env: E,
        state: S,
        input: I,
    ) -> O
    where
        M: DeviceSend + Module<I, E, S, Output = O>,
        I: DeviceSend,
        E: DeviceSend,
        S: DeviceSend,
        O: DeviceOutput,
    {
        module.forward(device, env, state, input)
    }

    /// The hub cache's directory of the files of checkpoint `repo` at `revision` that `include`
    /// matches, fetched there once.
    #[cfg(test)]
    pub(crate) fn snapshot((repo, revision): (&str, &str), include: &[&str]) -> PathBuf {
        let mut command = Command::new("uvx");
        command.args(["--from", "huggingface-hub", "hf", "download"]);
        command.args([repo, "--revision", revision, "--quiet"]);
        for pattern in include {
            command.args(["--include", pattern]);
        }
        let output = command
            .stderr(Stdio::inherit())
            .output()
            .expect("uvx fetches the test checkpoint");
        assert!(output.status.success(), "the {repo} download failed");
        String::from_utf8(output.stdout).unwrap().trim().into()
    }
}
