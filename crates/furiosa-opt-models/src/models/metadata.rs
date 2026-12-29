//! What a call reads beside its input and weights, packed on the host and placed on a device in one
//! transfer.

use crate::Error;
use crate::tensor::{Dtype, Memory, Running, Tensor, device, host};
use furiosa_opt_std::prelude::{self, Device, HbmBuffer};
use furiosa_opt_std::runtime::{IntoOutput, Prepared, Returned, Submitted, Work};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// Bytes every array of a call's metadata starts at: a transfer from an array starting mid-burst
/// runs several times slower than one from an aligned start.
const ALIGNMENT: usize = 256;

/// The metadata of one call in memory `X`: the arrays its launches read, and the `Layout` a model
/// packed them by, which only that model reads. A framework packs a call's while the device still
/// runs the call before it.
pub struct Metadata<Layout, X: Memory = device::Dram> {
    /// The arrays' values, one array after another.
    operands: Tensor<X>,
    shared: Arc<Shared<Layout>>,
}

/// What the metadata of a call says of itself in either memory.
struct Shared<Layout> {
    /// Where each array lies, with room for as many values as its launch may read.
    arrays: Vec<Range<usize>>,
    layout: Layout,
}

impl<Layout, X: Memory> Clone for Metadata<Layout, X> {
    fn clone(&self) -> Self {
        Self {
            operands: self.operands.clone(),
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<Layout, X: Memory> fmt::Debug for Metadata<Layout, X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Metadata")
            .field("arrays", &self.shared.arrays)
            .finish_non_exhaustive()
    }
}

impl<Layout, X: Memory> Metadata<Layout, X> {
    pub(crate) fn layout(&self) -> &Layout {
        &self.shared.layout
    }

    /// Bytes the arrays span on each chip.
    fn capacity(&self) -> usize {
        let ends = self.shared.arrays.iter().map(|array| array.end);
        ends.max().unwrap_or(0).next_multiple_of(ALIGNMENT)
    }
}

impl<Layout> Metadata<Layout, host::Dram> {
    /// Packs `arrays`, each its I32 values and the words its launch may read.
    pub(crate) fn pack(arrays: &[(Vec<i32>, usize)], layout: Layout) -> Result<Self, Error> {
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
            operands: Tensor::<host::Dram>::from_bytes(&bytes, vec![bytes.len()], Dtype::U8)?,
            shared: Arc::new(Shared {
                arrays: ranges,
                layout,
            }),
        })
    }

    /// Prepares a copy to every chip of `device` in one transfer: `.await` runs it, `.submit()`
    /// only starts it, and [`Prepared::output`] writes it into metadata placed before.
    pub fn to_device<'a>(&'a self, device: &'a mut Device) -> Prepared<Place<'a, Layout>> {
        Prepared::new(Place {
            source: self,
            device,
            output: Returned,
        })
    }
}

impl<Layout> Metadata<Layout> {
    /// Uninitialized memory of `device` that holds what `host` packs.
    pub fn empty(device: &Device, host: &Metadata<Layout, host::Dram>) -> Result<Self, Error> {
        Ok(Self {
            operands: Tensor::<device::Dram>::empty(device, vec![host.capacity()], Dtype::U8)?,
            shared: Arc::clone(&host.shared),
        })
    }

    /// A view of each array, in the order they were packed.
    pub(crate) fn views(&self) -> Result<Vec<HbmBuffer>, Error> {
        (self.shared.arrays.iter())
            .map(|array| Ok(self.operands.buffer().alias(array.clone())?))
            .collect()
    }

    /// Starts the copy of `source` into this memory.
    fn fill(
        &mut self,
        device: &mut Device,
        source: &Metadata<Layout, host::Dram>,
    ) -> Result<Running<()>, prelude::Error> {
        if self.capacity() < source.capacity() {
            return Err(prelude::Error::Invalid(
                "the placed metadata has no room for the packed one",
            ));
        }
        let mut filled = (self.operands.slice(0..source.operands.shape()[0])).map_err(refused)?;
        self.shared = Arc::clone(&source.shared);
        let copy = source.operands.to_device(device).output(&mut filled);
        Ok(Box::pin(copy.submit()))
    }
}

/// The next of `views`, which hold one for each array of a call's metadata.
pub(crate) fn viewed(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<HbmBuffer, Error> {
    (views.next()).ok_or_else(|| Error::InvalidInput("metadata of another model".into()))
}

/// A copy of packed metadata to every chip of a device, as a [`Prepared`] holds it: into new
/// memory, or into `output` once [`Prepared::output`] names it.
pub struct Place<'a, Layout, Output = Returned> {
    source: &'a Metadata<Layout, host::Dram>,
    device: &'a mut Device,
    output: Output,
}

impl<Layout: Send + Sync + 'static> Work for Place<'_, Layout> {
    type Output = Metadata<Layout>;
    type Future = Running<Self::Output>;

    fn submit(self) -> Submitted<Self::Future> {
        let Self {
            source,
            device,
            output: Returned,
        } = self;
        let placed = (Metadata::empty(device, source).map_err(refused))
            .and_then(|mut placed| Ok((placed.fill(device, source)?, placed)));
        Submitted::new(Box::pin(async move {
            let (copy, placed) = placed?;
            copy.await?;
            Ok(placed)
        }))
    }
}

impl<Layout> Work for Place<'_, Layout, &mut Metadata<Layout>> {
    type Output = ();
    type Future = Running<()>;

    fn submit(self) -> Submitted<Self::Future> {
        let copy = self.output.fill(self.device, self.source);
        Submitted::new(Box::pin(async move { copy?.await }))
    }
}

/// Fails if the target has less room than the metadata packed.
impl<'a, 'h, Layout: Send + Sync + 'static> IntoOutput<&'h mut Metadata<Layout>>
    for Place<'a, Layout>
{
    type Write = Place<'a, Layout, &'h mut Metadata<Layout>>;

    fn output(self, output: &'h mut Metadata<Layout>) -> Self::Write {
        Place {
            source: self.source,
            device: self.device,
            output,
        }
    }
}

/// The runtime's error that `error` carries, as a prepared copy reports it.
fn refused(error: Error) -> prelude::Error {
    match error {
        Error::Device(source) => source,
        _ => prelude::Error::Invalid("the metadata does not fit device memory"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::Topology;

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

    /// On every chip each view leads with its array's values and spans its words, whether the copy
    /// is awaited, only submitted, or written into memory placed before; one without room for it is
    /// refused.
    #[tokio::test]
    async fn places_every_array_in_one_copy() -> Result<(), Error> {
        for chips in [1, 2] {
            let mut device = furiosa_opt_kernels::tests::open(Topology { chips, pes: 8 });
            let packed = Metadata::pack(&[(vec![7], 1), (vec![1, 2, 3], 70), (vec![9; 4], 4)], ())?;
            let awaited = packed.to_device(&mut device).await?;
            let submitted = packed.to_device(&mut device).submit().await?;
            let mut reused = Metadata::empty(&device, &packed)?;
            let copy = packed.to_device(&mut device).output(&mut reused).submit();
            copy.await?;
            for placed in [awaited, submitted, reused] {
                let views = placed.views()?;
                assert_eq!([4, 280, 16], [0, 1, 2].map(|at| views[at].size()));
                for (view, values) in views.iter().zip([&[7][..], &[1, 2, 3], &[9; 4]]) {
                    let held = words(&mut device, view).await?;
                    assert_eq!(held.len(), usize::from(chips));
                    assert!(held.iter().all(|chip| chip.starts_with(values)), "{held:?}");
                }
            }
            let long = Metadata::pack(&[(vec![0; 256], 256)], ())?;
            let mut short = Metadata::empty(&device, &packed)?;
            let refused = long.to_device(&mut device).output(&mut short).await;
            assert!(matches!(refused, Err(prelude::Error::Invalid(_))));
        }
        Ok(())
    }

    /// Metadata of no array, as a call of no image packs, places an empty buffer.
    #[tokio::test]
    async fn places_no_array() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let packed = Metadata::pack(&[], ())?;
        assert!(packed.to_device(&mut device).await?.views()?.is_empty());
        Ok(())
    }
}
