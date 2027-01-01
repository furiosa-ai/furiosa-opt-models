//! Move caller-supplied devices through sequential model startup by exact placement.

use furiosa_opt_std::prelude::{Device, Placement};

use crate::EngineError;

#[derive(Default)]
pub(crate) enum Devices {
    #[default]
    OpenNormally,
    Supplied(Vec<Device>),
}

impl Devices {
    pub(crate) fn supplied(devices: Vec<Device>) -> Self {
        Self::Supplied(devices)
    }

    pub(crate) fn open(&mut self, placement: Placement) -> Result<Device, EngineError> {
        let Self::Supplied(pool) = self else {
            return Device::new(placement).map_err(|error| EngineError::Device(error.to_string()));
        };
        let index = pool
            .iter()
            .position(|device| device.placement() == &placement)
            .ok_or_else(|| EngineError::Config(format!("no preopened device for {placement:?}")))?;
        Ok(pool.remove(index))
    }

    pub(crate) fn finish(self) -> Result<(), EngineError> {
        match self {
            Self::OpenNormally => Ok(()),
            Self::Supplied(devices) if devices.is_empty() => Ok(()),
            Self::Supplied(_) => Err(EngineError::Config("unused preopened devices".into())),
        }
    }
}
