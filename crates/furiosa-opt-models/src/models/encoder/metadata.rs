//! How the rows of a call are packed into launches, and the metadata of a vision encoder's call:
//! those launches, and where each patch lies in its frame.

use super::Image;
use crate::Error;
use crate::models::packed::{PackedArrays, Place, ToDevice};
use crate::tensor::{Memory, Rows, Running, device, host};
use furiosa_opt_kernels::modules::multimodal::{self, Coordinate};
use furiosa_opt_std::prelude::{self, *};
use furiosa_opt_std::runtime::Prepared;
use std::ops::Range;
use std::sync::Arc;

/// The metadata of one call of a vision encoder in memory `X`: the launches that embed its images,
/// and each patch's place in the position table.
#[derive(Clone, Debug)]
pub struct Metadata<X: Memory = device::Dram> {
    pub(super) arrays: PackedArrays<X>,
    /// The rows of each image.
    pub(super) images: Arc<[usize]>,
    /// The launches, in the order they run.
    pub(super) launches: Arc<[Batch]>,
}

impl Metadata {
    /// Uninitialized memory of `device` that holds what `host` packs.
    pub fn empty(device: &Device, host: &Metadata<host::Dram>) -> Result<Self, Error> {
        Place::empty(device, host)
    }
}

impl Metadata<host::Dram> {
    /// Prepares a copy to every chip of `device` in one transfer: `.await` runs it, `.submit()`
    /// only starts it, and [`Prepared::output`] writes it into metadata placed before.
    pub fn to_device<'a>(&'a self, device: &'a mut Device) -> Prepared<ToDevice<'a, Self>> {
        Place::to_device(self, device)
    }

    /// This call's metadata over `arrays` on a device.
    fn with(&self, arrays: PackedArrays) -> Metadata {
        Metadata {
            arrays,
            images: Arc::clone(&self.images),
            launches: Arc::clone(&self.launches),
        }
    }

    /// Packs `images` into launches of `E`; refuses patches of another width and a position past its
    /// table.
    pub(super) fn images<E: multimodal::Vision>(images: &[Image]) -> Result<Self, Error> {
        let positions = images.iter().flat_map(|image| image.positions.iter());
        let limit = E::Positions::SIZE;
        if positions.flatten().any(|&at| at as usize >= limit) {
            return Err(Error::InvalidInput(format!(
                "a patch position reaches past the {limit} positions"
            )));
        }
        let counts = (images.iter())
            .map(|image| Ok(Rows::<bf16, Symbol<E::Patch>>::of(&image.patches)?.len()))
            .collect::<Result<Vec<_>, Error>>()?;
        let batches = Batch::pack(counts.iter().copied(), E::LargeRows::SIZE);
        let mut arrays = Vec::with_capacity(2 * batches.len());
        for batch in &batches {
            let envelope = match batch.rows <= E::SmallRows::SIZE {
                true => E::SmallRows::SIZE,
                false => E::LargeRows::SIZE,
            };
            for coordinate in [Coordinate::X, Coordinate::Y] {
                let positions = (batch.items.iter())
                    .flat_map(|item| &images[item.item].positions[item.rows.clone()]);
                let mut offsets: Vec<i32> = positions
                    .map(|xy| E::offset(xy[coordinate.index()] as usize, coordinate))
                    .collect();
                // Unused patch rows are independent, but their offsets still index the position table.
                offsets.resize(envelope, E::offset(0, coordinate));
                arrays.push((offsets, envelope));
            }
        }
        Ok(Self {
            arrays: PackedArrays::pack(&arrays)?,
            images: counts.into(),
            launches: batches.into(),
        })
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

/// A consecutive part of one input item's rows.
#[derive(Debug)]
pub(super) struct ItemRows {
    pub(super) item: usize,
    pub(super) rows: Range<usize>,
    /// The first of them among the launch's rows.
    pub(super) at: usize,
}

/// The consecutive item rows one launch embeds, and their total row count.
#[derive(Debug)]
pub(super) struct Batch {
    pub(super) items: Vec<ItemRows>,
    pub(super) rows: usize,
}

impl Batch {
    /// Launches of items of `rows` rows each, packed into at most `largest` rows in order;
    /// oversized items split and zero-row items need no launch.
    pub(super) fn pack(rows: impl IntoIterator<Item = usize>, largest: usize) -> Vec<Self> {
        // Modality registration enforces positive, ordered launch row counts at compile time.
        let mut batches = Vec::<Batch>::new();
        for (item, count) in rows.into_iter().enumerate() {
            if count == 0 {
                continue;
            }

            if count <= largest
                && batches
                    .last()
                    .is_some_and(|batch| count > largest - batch.rows)
            {
                batches.push(Batch {
                    items: Vec::new(),
                    rows: 0,
                });
            }

            let mut start = 0;
            while start < count {
                if batches.last().is_none_or(|batch| batch.rows == largest) {
                    batches.push(Batch {
                        items: Vec::new(),
                        rows: 0,
                    });
                }
                let batch = batches.last_mut().expect("a launch was just added");
                let rows = (count - start).min(largest - batch.rows);
                let end = start + rows;
                batch.items.push(ItemRows {
                    item,
                    rows: start..end,
                    at: batch.rows,
                });
                batch.rows += end - start;
                start = end;
            }
        }
        batches
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dtype, Tensor};
    use furiosa_opt_kernels::models::vision_language::gemma4_unified::Encoder;
    use furiosa_opt_kernels::tensor::memory::Dram;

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
                let rows: usize = batch.items.iter().map(|item| item.rows.len()).sum();
                assert_eq!(batch.rows, rows, "{counts:?}");
                assert!((1..=LARGEST).contains(&rows), "{counts:?}");
            }
            let held = (packed.iter().flat_map(|batch| &batch.items))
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
        let width = <Encoder<Dram> as multimodal::Vision>::Patch::SIZE;
        let patch = Tensor::<device::Dram>::empty(&device, vec![1, width], Dtype::Bf16)?;
        let pack = |position| {
            let image = Image::new(patch.clone(), vec![position])?;
            Metadata::images::<Encoder<Dram>>(&[image])
        };
        pack([1119, 1119])?;
        for position in [[1120, 0], [0, 1120]] {
            assert!(matches!(pack(position), Err(Error::InvalidInput(_))));
        }
        Ok(())
    }
}
