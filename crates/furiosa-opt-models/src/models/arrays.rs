//! The arrays a call reads beside its input and parameters, packed on the host and placed on a device
//! in one transfer.
//!
//! - A model's metadata owns the [`Arrays`] its launches read, beside what the host keeps of the
//!   call.
//! - Both [`Place`] on a device: [`ToDevice`] is the copy, into new memory or into metadata placed
//!   before.

use crate::Error;
use crate::tensor::{Dtype, Memory, Running, Tensor, accepted, device, host};
use furiosa_opt_std::prelude::{self, Device, HbmBuffer};
use furiosa_opt_std::runtime::{IntoOutput, Prepared, Returned, Submitted, Work};
use std::ops::Range;
use std::sync::Arc;

/// Bytes every array starts at: a transfer from an array starting mid-burst runs several times slower
/// than one from an aligned start.
const ALIGNMENT: usize = 256;

/// The values of an array and the words its launch may read.
pub(crate) type Array = (Vec<i32>, usize);

/// The I32 arrays of one call in memory `X`, one after another.
#[derive(Clone, Debug)]
pub(crate) struct Arrays<X: Memory = device::Dram> {
    /// Written only while no clone shares it, as each keeps its own `ranges`.
    values: Arc<Tensor<X>>,
    /// Where each array lies, with room for as many values as its launch may read; none in device
    /// memory that no copy filled.
    ranges: Option<Arc<[Range<usize>]>>,
}

impl Arrays<host::Dram> {
    /// Packs `arrays` in order.
    pub(crate) fn pack(arrays: &[Array]) -> Result<Self, Error> {
        // Each array starts past the values of the one before it: a launch reads an array only
        // within its values, so the room left past them may overlap the arrays after it.
        let mut bytes = Vec::<u8>::new();
        let mut ranges = Vec::with_capacity(arrays.len());
        for (values, words) in arrays {
            assert!(values.len() <= *words, "an array's values fit its words");
            bytes.resize(bytes.len().next_multiple_of(ALIGNMENT), 0);
            ranges.push(bytes.len()..bytes.len() + words * size_of::<i32>());
            bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        }
        Ok(Self {
            values: Arc::new(Tensor::<host::Dram>::from_bytes(
                &bytes,
                vec![bytes.len()],
                Dtype::U8,
            )?),
            ranges: Some(ranges.into()),
        })
    }

    /// Bytes the arrays span on each chip, with the room of the last one's launch.
    fn span(&self) -> usize {
        let ranges = self.ranges.iter().flat_map(|ranges| ranges.iter());
        ranges
            .map(|range| range.end)
            .max()
            .unwrap_or(0)
            .next_multiple_of(ALIGNMENT)
    }
}

impl<X: Memory> Arrays<X> {
    /// Lays the arrays out as `packed`, whose values `copy` writes here, once the device accepted
    /// the copy.
    fn adopt(
        &mut self,
        packed: &Arrays<host::Dram>,
        copy: Running<()>,
    ) -> Result<Running<()>, prelude::Error> {
        let copy = accepted(copy)?;
        self.ranges = packed.ranges.clone();
        Ok(copy)
    }
}

impl Arrays {
    /// A view of each array, in the order they were packed; refused before a copy filled them.
    pub(crate) fn unpack(&self) -> Result<Vec<HbmBuffer>, Error> {
        let ranges = (self.ranges.as_ref())
            .ok_or_else(|| Error::invalid("no copy filled the metadata of this call"))?;
        (ranges.iter())
            .map(|range| Ok(self.values.buffer().alias(range.clone())?))
            .collect()
    }

    /// The next of `views`, which hold one for each array of a call.
    pub(crate) fn next(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<HbmBuffer, Error> {
        (views.next()).ok_or_else(|| Error::InvalidInput("metadata of another model".into()))
    }
}

/// What the host packed of a call, which one copy places on a device.
pub trait Place: Sized {
    type Placed: Send + 'static;

    /// Uninitialized memory of `device` with room for what `host` packs, which no call reads before
    /// a copy fills it.
    fn empty(device: &Device, host: &Self) -> Result<Self::Placed, Error>;

    /// Starts the copy into `placed`, which stays as it was if a clone shares it, it has no room or
    /// the device refuses the copy.
    fn fill(
        &self,
        device: &mut Device,
        placed: &mut Self::Placed,
    ) -> Result<Running<()>, prelude::Error>;

    /// Prepares a copy to every chip of `device` in one transfer.
    fn to_device<'a>(&'a self, device: &'a mut Device) -> Prepared<ToDevice<'a, Self>> {
        Prepared::new(ToDevice {
            source: self,
            device,
            output: Returned,
        })
    }
}

impl Place for Arrays<host::Dram> {
    type Placed = Arrays;

    fn empty(device: &Device, host: &Self) -> Result<Arrays, Error> {
        Ok(Arrays {
            values: Arc::new(Tensor::<device::Dram>::empty(
                device,
                vec![host.span()],
                Dtype::U8,
            )?),
            ranges: None,
        })
    }

    fn fill(
        &self,
        device: &mut Device,
        placed: &mut Arrays,
    ) -> Result<Running<()>, prelude::Error> {
        if placed.values.buffer().size() < self.span() {
            return Err(prelude::Error::Invalid(
                "the placed metadata has no room for the packed one",
            ));
        }
        let values = Arc::get_mut(&mut placed.values).ok_or(prelude::Error::Invalid(
            "another owner shares the placed metadata",
        ))?;
        let mut filled = values.slice(0..self.values.shape()[0]).map_err(refused)?;
        let copy = self.values.to_device(device).output(&mut filled);
        placed.adopt(self, Box::pin(copy.submit()))
    }
}

/// The runtime's error that `error` carries, as a prepared copy reports it.
fn refused(error: Error) -> prelude::Error {
    match error {
        Error::Device(source) => source,
        _ => prelude::Error::Invalid("the metadata does not fit device memory"),
    }
}

/// A copy of `source` to every chip of a device, as a [`Prepared`] holds it: into new memory, or into
/// `output` once [`Prepared::output`] names it.
pub struct ToDevice<'a, Source, Output = Returned> {
    source: &'a Source,
    device: &'a mut Device,
    output: Output,
}

impl<Source: Place> Work for ToDevice<'_, Source> {
    type Output = Source::Placed;
    type Future = Running<Self::Output>;

    fn submit(self) -> Submitted<Self::Future> {
        let Self {
            source,
            device,
            output: Returned,
        } = self;
        let placed = (Source::empty(device, source).map_err(refused))
            .and_then(|mut placed| Ok((source.fill(device, &mut placed)?, placed)));
        Submitted::new(Box::pin(async move {
            let (copy, placed) = placed?;
            copy.await?;
            Ok(placed)
        }))
    }
}

impl<Source: Place> Work for ToDevice<'_, Source, &mut Source::Placed> {
    type Output = ();
    type Future = Running<()>;

    fn submit(self) -> Submitted<Self::Future> {
        let copy = self.source.fill(self.device, self.output);
        Submitted::new(Box::pin(async move { copy?.await }))
    }
}

/// Fails if the target has less room than the source packed, or shares its memory with a clone.
impl<'a, 'h, Source: Place> IntoOutput<&'h mut Source::Placed> for ToDevice<'a, Source> {
    type Write = ToDevice<'a, Source, &'h mut Source::Placed>;

    fn output(self, output: &'h mut Source::Placed) -> Self::Write {
        ToDevice {
            source: self.source,
            device: self.device,
            output,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::{DeviceError, Topology};
    use std::future;

    /// Each chip's I32 words of `buffer`, read back once the writes submitted before it completed.
    async fn words(device: &mut Device, buffer: &HbmBuffer) -> Result<Vec<Vec<i32>>, Error> {
        let mut host = vec![0; buffer.size() * usize::from(device.topology().chips)];
        (buffer.to_host(&mut device.pdma))
            .output(&mut host[..])
            .await?;
        Ok((host.chunks(buffer.size()))
            .map(|chip| {
                (chip.as_chunks::<4>().0.iter())
                    .map(|&word| i32::from_le_bytes(word))
                    .collect()
            })
            .collect())
    }

    /// A copy the device refuses leaves the arrays where they lay; one it accepts lays them out anew.
    #[test]
    fn keeps_its_layout_when_a_copy_is_refused() -> Result<(), Error> {
        let mut placed = Arrays::pack(&[(vec![7], 1), (vec![1, 2, 3], 70)])?;
        let packed = Arrays::pack(&[(vec![5], 1)])?;
        let held = placed.ranges.clone();
        let foreign = future::ready(Err(DeviceError::ForeignBuffer.into()));
        let refused = placed.adopt(&packed, Box::pin(foreign));
        assert_eq!(placed.ranges, held, "a refused copy moved the arrays");
        assert!(matches!(
            refused.map(drop),
            Err(prelude::Error::Device(DeviceError::ForeignBuffer))
        ));
        drop(placed.adopt(&packed, Box::pin(future::pending()))?);
        assert_eq!(placed.ranges, packed.ranges);
        Ok(())
    }

    /// Arrays are read only once a copy filled them, and a clone keeps the values it was made with.
    #[tokio::test]
    async fn reads_only_the_values_it_was_filled_with() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let first = Arrays::pack(&[(vec![7], 1), (vec![1, 2, 3], 3)])?;
        let second = Arrays::pack(&[(vec![9; 4], 4)])?;
        let mut placed = Place::empty(&device, &first)?;
        assert!(matches!(placed.unpack(), Err(Error::InvalidInput(_))));
        first.to_device(&mut device).output(&mut placed).await?;

        let clone = placed.clone();
        let refused = second.to_device(&mut device).output(&mut placed).await;
        assert!(matches!(refused, Err(prelude::Error::Invalid(_))));
        for arrays in [&placed, &clone] {
            let views = arrays.unpack()?;
            assert_eq!(words(&mut device, &views[0]).await?, [[7]]);
            assert_eq!(words(&mut device, &views[1]).await?, [[1, 2, 3]]);
        }
        drop(clone);
        second.to_device(&mut device).output(&mut placed).await?;
        assert_eq!(words(&mut device, &placed.unpack()?[0]).await?, [[9; 4]]);
        Ok(())
    }

    /// Each view leads with its array's values on every chip, however the copy is driven.
    #[tokio::test]
    async fn places_every_array_in_one_copy() -> Result<(), Error> {
        for chips in [1, 2] {
            let mut device = furiosa_opt_kernels::tests::open(Topology { chips, pes: 8 });
            let packed = Arrays::pack(&[(vec![7], 1), (vec![1, 2, 3], 70), (vec![9; 4], 4)])?;
            let awaited = packed.to_device(&mut device).await?;
            let submitted = packed.to_device(&mut device).submit().await?;
            let mut reused = Place::empty(&device, &packed)?;
            let copy = packed.to_device(&mut device).output(&mut reused).submit();
            copy.await?;
            // A smaller call leaves the memory's room to the larger one after it.
            let small = Arrays::pack(&[(vec![5], 1)])?;
            for call in [&small, &packed] {
                call.to_device(&mut device).output(&mut reused).await?;
            }
            for placed in [awaited, submitted, reused] {
                let views = placed.unpack()?;
                assert_eq!([4, 280, 16], [0, 1, 2].map(|at| views[at].size()));
                for (view, values) in views.iter().zip([&[7][..], &[1, 2, 3], &[9; 4]]) {
                    let held = words(&mut device, view).await?;
                    assert_eq!(held.len(), usize::from(chips));
                    assert!(held.iter().all(|chip| chip.starts_with(values)), "{held:?}");
                }
            }
            let long = Arrays::pack(&[(vec![0; 256], 256)])?;
            let mut short = Place::empty(&device, &packed)?;
            let refused = long.to_device(&mut device).output(&mut short).await;
            assert!(matches!(refused, Err(prelude::Error::Invalid(_))));
            let none = Arrays::pack(&[])?.to_device(&mut device).await?;
            assert!(none.unpack()?.is_empty());
        }
        Ok(())
    }
}
