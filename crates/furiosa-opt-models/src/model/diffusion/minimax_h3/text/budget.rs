//! How many encoder layers stay in device memory beside everything a call may allocate.

use crate::Error;
use crate::tensor::{Staged, StagedTensor};
use furiosa_opt_kernels::tensor::memory::{Map, Transfer, Visitor};
use furiosa_opt_std::prelude::*;
use std::convert::Infallible;

/// Streamed layers a call may hold at once.
pub(super) const SLOTS: usize = 3;

/// Layers of `layer` bytes that fit in `available` bytes beside `reserved` ones, `layers` at most.
pub(super) fn resident(
    available: usize,
    reserved: usize,
    layer: usize,
    layers: usize,
) -> Result<usize, Error> {
    let spare = available.checked_sub(reserved).ok_or_else(|| {
        Error::OutOfMemory(format!(
            "{available} free bytes/chip do not hold the {reserved} bytes that calls allocate"
        ))
    })?;
    Ok(layers.min(spare / layer))
}

/// Bytes a chip of `device` gives up for the leaves of `tree`, one allocation each.
pub(super) fn footprint<T: Transfer>(tree: &T::In<Staged>, device: &Device) -> usize {
    let mut footprint = Footprint {
        alignment: device.memory().alignment(),
        bytes: 0,
    };
    let Ok(_) = T::map::<Staged, Staged, _>(tree, &mut footprint);
    footprint.bytes
}

struct Footprint {
    alignment: usize,
    bytes: usize,
}

impl Visitor for Footprint {
    type Error = Infallible;

    fn enter(&mut self, _: &'static str) {}

    fn enter_element(&mut self, _: usize) {}

    fn leave(&mut self) {}
}

impl<'a> Map<'a, Staged, Staged> for Footprint {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a StagedTensor<D, Chip, Element>,
    ) -> Result<StagedTensor<D, Chip, Element>, Infallible> {
        let bytes = HbmTensor::<D, Chip, Element>::size() / Chip::SIZE;
        self.bytes += bytes.next_multiple_of(self.alignment);
        Ok(from.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Image;

    /// An exact fit keeps a layer that one byte less does not, no more layers stay than there are,
    /// and calls that do not fit are refused.
    #[test]
    fn keeps_the_layers_that_fit_beside_calls() {
        for (available, layers) in [(79, 3), (78, 2), (49, 0), (1000, 6)] {
            assert_eq!(resident(available, 49, 10, 6).unwrap(), layers);
        }
        assert!(matches!(
            resident(48, 49, 10, 6),
            Err(Error::OutOfMemory(_))
        ));
    }

    /// A leaf counts what one upload of it takes from every chip.
    #[test]
    fn counts_the_bytes_an_upload_takes() -> Result<(), Error> {
        axes![Out = 3, In = 100];
        type Leaf = HbmTensor<bf16, m![1], m![Out, In]>;
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let image = Image::new(HostBuffer::zero(Out::SIZE * In::SIZE * 2), 1);
        let host = StagedTensor::<bf16, m![1], m![Out, In]>::new(vec![image]);
        let before = device.memory().usage().available;
        let leaf = crate::checkpoint::upload::<Leaf>(&host, &mut device)?;
        let taken = before - device.memory().usage().available;
        assert_eq!(taken, footprint::<Leaf>(&host, &device));
        drop(leaf);
        Ok(())
    }
}
