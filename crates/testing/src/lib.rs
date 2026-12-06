//! Shared test helpers for opening RNGD devices behind a host lock.

use std::fs::OpenOptions;
use std::thread;
use std::time::{Duration, Instant};

use furiosa_opt_std::prelude::{Device, DeviceError, Error, Topology};

const GATE: &str = "/tmp/furiosa-rngd-gate.lock";
const POLL: Duration = Duration::from_millis(50);
const TIMEOUT: Duration = Duration::from_secs(600);

/// Opens a device of `topology`, queueing behind a host lock until enough chips are free.
pub fn open(topology: Topology) -> Device {
    let gate = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(GATE)
        .unwrap_or_else(|error| panic!("opening {GATE}: {error}"));
    gate.lock()
        .unwrap_or_else(|error| panic!("locking {GATE}: {error}"));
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
