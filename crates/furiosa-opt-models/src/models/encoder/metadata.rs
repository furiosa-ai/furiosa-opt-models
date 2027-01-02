//! How the rows of a call are packed into launches, and the metadata of a vision encoder's call:
//! those launches, and where each patch lies in its frame.

use super::Image;
use crate::Error;
use crate::models::arrays::{Arrays, Place, ToDevice};
use crate::tensor::{Memory, Rows, Running, device, host};
use furiosa_opt_kernels::models::vision_language::gemma4::{
    Coordinates, Embed, LargeRows, Patch, Positions, SmallRows,
};
use furiosa_opt_std::prelude::{self, *};
use furiosa_opt_std::runtime::Prepared;
use std::ops::Range;
use std::sync::Arc;

/// The metadata of one call of a vision encoder in memory `X`: the launches that embed its images,
/// and each patch's place in the position table.
#[derive(Clone, Debug)]
pub struct Metadata<X: Memory = device::Dram> {
    pub(super) arrays: Arrays<X>,
    /// The rows of each image.
    pub(super) images: Arc<[usize]>,
    /// The launches, in the order they run.
    pub(super) launches: Arc<[Batch]>,
}

impl Metadata {
    /// Uninitialized memory of `device` with room for what `host` packs, which a call refuses before
    /// a copy fills it.
    pub fn empty(device: &Device, host: &Metadata<host::Dram>) -> Result<Self, Error> {
        Place::empty(device, host)
    }
}

impl Metadata<host::Dram> {
    /// Packs `images` into launches; refuses patches of another width and a position past the
    /// table.
    pub(super) fn pack(images: &[Image]) -> Result<Self, Error> {
        let positions = images.iter().flat_map(|image| image.positions.iter());
        let limit = Positions::SIZE;
        if positions.flatten().any(|&at| at as usize >= limit) {
            return Err(Error::InvalidInput(format!(
                "a patch position reaches past the {limit} positions"
            )));
        }
        let counts = (images.iter())
            .map(|image| Ok(Rows::<bf16, m![Patch]>::of(&image.patches)?.len()))
            .collect::<Result<Vec<_>, Error>>()?;
        let batches = Batch::pack(counts.iter().copied(), LargeRows::SIZE);
        let mut arrays = Vec::with_capacity(Coordinates::SIZE * batches.len());
        for batch in &batches {
            let envelope = batch.envelope(ENVELOPES);
            for coordinate in 0..Coordinates::SIZE {
                // The byte offset of a position's row: the table's rows alternate coordinates.
                let offset = |position: i32| {
                    let row = Coordinates::SIZE * position as usize + coordinate;
                    (row * Embed::SIZE * size_of::<bf16>()) as i32
                };
                let positions = (batch.0.iter())
                    .flat_map(|part| &images[part.item].positions[part.rows.clone()]);
                let mut offsets: Vec<_> = positions.map(|xy| offset(xy[coordinate])).collect();
                // Unused patch rows are independent, but their offsets still index the table.
                offsets.resize(envelope, offset(0));
                arrays.push((offsets, envelope));
            }
        }
        Ok(Self {
            arrays: Arrays::pack(&arrays)?,
            images: counts.into(),
            launches: batches.into(),
        })
    }

    /// Prepares a copy to every chip of `device` in one transfer: `.await` runs it, `.submit()`
    /// only starts it, and [`Prepared::output`] writes it into metadata placed before, which no
    /// clone may share.
    pub fn to_device<'a>(&'a self, device: &'a mut Device) -> Prepared<ToDevice<'a, Self>> {
        Place::to_device(self, device)
    }

    /// This call's metadata over `arrays` on a device.
    fn with(&self, arrays: Arrays) -> Metadata {
        Metadata {
            arrays,
            images: Arc::clone(&self.images),
            launches: Arc::clone(&self.launches),
        }
    }
}

impl Place for Metadata<host::Dram> {
    type Placed = Metadata;

    fn empty(device: &Device, host: &Self) -> Result<Metadata, Error> {
        Ok(host.with(Place::empty(device, &host.arrays)?))
    }

    fn fill(
        &self,
        device: &mut Device,
        placed: &mut Metadata,
    ) -> Result<Running<()>, prelude::Error> {
        let copy = self.arrays.fill(device, &mut placed.arrays)?;
        *placed = self.with(placed.arrays.clone());
        Ok(copy)
    }
}

/// The rows one launch takes: consecutive parts of items, in order and with no row between them.
#[derive(Debug)]
pub(super) struct Batch(pub(super) Vec<ItemRows>);

/// A consecutive part of one input item's rows.
#[derive(Debug)]
pub(super) struct ItemRows {
    pub(super) item: usize,
    pub(super) rows: Range<usize>,
    /// The first of them among the launch's rows.
    pub(super) at: usize,
}

impl Batch {
    /// Launches of items of `rows` rows each, packed into at most `largest` rows in order;
    /// oversized items split and zero-row items need no launch.
    pub(super) fn pack(rows: impl IntoIterator<Item = usize>, largest: usize) -> Vec<Self> {
        let mut batches = Vec::<Self>::new();
        for (item, count) in rows.into_iter().enumerate() {
            let mut start = 0;
            while start < count {
                let free = batches.last().map_or(0, |batch| largest - batch.rows());
                if free == 0 || (free < count && count <= largest) {
                    batches.push(Self(Vec::new()));
                }
                let batch = batches.last_mut().expect("a launch was just added");
                let at = batch.rows();
                let end = count.min(start + largest - at);
                let rows = start..end;
                batch.0.push(ItemRows { item, rows, at });
                start = end;
            }
        }
        batches
    }

    /// The smaller of the two `envelopes` that holds its rows.
    pub(super) fn envelope(&self, [small, large]: [usize; 2]) -> usize {
        if self.rows() <= small { small } else { large }
    }

    fn rows(&self) -> usize {
        self.0.last().map_or(0, |part| part.at + part.rows.len())
    }
}

/// The rows a launch is compiled for.
pub(super) const ENVELOPES: [usize; 2] = [SmallRows::SIZE, LargeRows::SIZE];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dtype, Tensor};

    /// Launches hold every row of every item once and in order, and none more than the largest.
    #[test]
    fn covers_every_row() {
        const LARGEST: usize = 2304;
        for counts in [
            &[256, 256, 2304][..],
            &[1800, 504, 1],
            &[256, 2305],
            &[0, 5, 0],
            &[0],
        ] {
            let packed = Batch::pack(counts.iter().copied(), LARGEST);
            for batch in &packed {
                let rows: usize = batch.0.iter().map(|item| item.rows.len()).sum();
                assert_eq!(batch.rows(), rows, "{counts:?}");
                assert!((1..=LARGEST).contains(&rows), "{counts:?}");
            }
            let held = (packed.iter().flat_map(|batch| &batch.0))
                .flat_map(|item| item.rows.clone().map(move |row| (item.item, row)));
            let given = (counts.iter().enumerate())
                .flat_map(|(item, &count)| (0..count).map(move |row| (item, row)));
            assert!(held.eq(given), "{counts:?}");
        }
    }

    /// A position of the table is taken and the first one past it refused.
    #[test]
    fn refuses_distant_positions() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let patch = Tensor::<device::Dram>::empty(&device, vec![1, Patch::SIZE], Dtype::Bf16)?;
        let pack = |position| {
            let image = Image::new(patch.clone(), vec![position])?;
            Metadata::pack(&[image])
        };
        pack([1119, 1119])?;
        for position in [[1120, 0], [0, 1120]] {
            assert!(matches!(pack(position), Err(Error::InvalidInput(_))));
        }
        Ok(())
    }
}
