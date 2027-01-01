//! Move caller-supplied devices through sequential model startup by exact placement.

use furiosa_opt_std::prelude::{Device, Placement};

use crate::ServeError;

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

    pub(crate) fn open(&mut self, placement: Placement) -> Result<Device, ServeError> {
        let Self::Supplied(pool) = self else {
            return Device::new(placement).map_err(|error| ServeError::Device(error.to_string()));
        };
        let index = pool
            .iter()
            .position(|device| device.placement() == &placement)
            .ok_or_else(|| ServeError::Config(format!("no preopened device for {placement:?}")))?;
        Ok(pool.remove(index))
    }

    pub(crate) fn finish(self) -> Result<(), ServeError> {
        match self {
            Self::OpenNormally => Ok(()),
            Self::Supplied(devices) if devices.is_empty() => Ok(()),
            Self::Supplied(_) => Err(ServeError::Config("unused preopened devices".into())),
        }
    }
}
