//! Consume preopened devices by exact placement, or open production devices normally.

use std::sync::{Arc, Mutex};

use furiosa_opt_std::prelude::{Device, Placement};

use crate::ServeError;

#[derive(Clone, Default)]
pub(crate) struct Devices(Option<Arc<Mutex<Vec<Device>>>>);

impl Devices {
    pub(crate) fn supplied(devices: Vec<Device>) -> Self {
        Self(Some(Arc::new(Mutex::new(devices))))
    }

    pub(crate) fn open(&self, placement: Placement) -> Result<Device, ServeError> {
        let Some(pool) = &self.0 else {
            return Device::new(placement).map_err(|error| ServeError::Device(error.to_string()));
        };
        let mut pool = pool
            .lock()
            .map_err(|_| ServeError::Internal("preopened device pool lock poisoned".into()))?;
        let index = pool
            .iter()
            .position(|device| device.placement() == &placement)
            .ok_or_else(|| ServeError::Config(format!("no preopened device for {placement:?}")))?;
        Ok(pool.remove(index))
    }

    pub(crate) fn finish(&self) -> Result<(), ServeError> {
        if let Some(pool) = &self.0 {
            let pool = pool
                .lock()
                .map_err(|_| ServeError::Internal("preopened device pool lock poisoned".into()))?;
            if !pool.is_empty() {
                return Err(ServeError::Config("unused preopened devices".into()));
            }
        }
        Ok(())
    }
}
