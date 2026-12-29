//! How the rows of a call are packed into launches, and the metadata of a vision encoder's call:
//! those launches, and where each patch lies in its frame.

use super::{Image, rows};
use crate::Error;
use crate::models;
use crate::tensor::{device, host};
use furiosa_opt_kernels::modules::multimodal::{self, Coordinate};
use furiosa_opt_std::prelude::*;
use std::ops::Range;

/// The metadata of one call of a vision encoder in memory `X`: the launches that embed its images,
/// and each patch's place in the position table.
pub type Metadata<X = device::Dram> = models::Metadata<Layout, X>;

/// The launches of a call and the rows each reads, opaque to callers.
#[derive(Debug)]
pub struct Layout {
    /// The rows of each image.
    pub(super) counts: Vec<usize>,
    pub(super) batches: Vec<Batch>,
}

/// Packs `images` into launches of `E`; refuses patches of another width and a position past its
/// table.
pub(super) fn images<E: multimodal::Vision>(
    images: &[Image],
) -> Result<Metadata<host::Dram>, Error> {
    let positions = images.iter().flat_map(|image| image.positions.iter());
    validate_positions(positions, E::Positions::SIZE)?;
    let counts = (images.iter())
        .map(|image| Ok(rows::<Symbol<E::Patch>>(&image.patches)?.len()))
        .collect::<Result<Vec<_>, Error>>()?;
    let batches = batches(counts.iter().copied(), E::LargeRows::SIZE);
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
    Metadata::pack(&arrays, Layout { counts, batches })
}

/// A consecutive part of one input item's rows.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ItemRows {
    pub(super) item: usize,
    pub(super) rows: Range<usize>,
}

/// The consecutive item rows one launch embeds, and their total row count.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Batch {
    pub(super) items: Vec<ItemRows>,
    pub(super) rows: usize,
}

/// Every position is within the encoder's table, refusing the first one past it.
pub(super) fn validate_positions<'a>(
    positions: impl IntoIterator<Item = &'a [i32; 2]>,
    limit: usize,
) -> Result<(), Error> {
    if positions
        .into_iter()
        .any(|xy| xy.iter().any(|&at| at as usize >= limit))
    {
        return Err(Error::InvalidInput(format!(
            "a patch position reaches past the {limit} positions"
        )));
    }
    Ok(())
}

/// Launches of items of `rows` rows each, packed into at most `largest` rows in order;
/// oversized items split and zero-row items need no launch.
pub(super) fn batches(rows: impl IntoIterator<Item = usize>, largest: usize) -> Vec<Batch> {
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
            if batches.last().map_or(true, |batch| batch.rows == largest) {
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
            });
            batch.rows += end - start;
            start = end;
        }
    }
    batches
}

#[cfg(test)]
mod tests {
    use super::{Batch, ItemRows, batches, validate_positions};
    use crate::Error;

    #[test]
    fn packs_ordered_items_at_small_and_large_boundaries() {
        // Two images fit one small launch; next image (video frames) needs a large launch.
        let packed = batches([256, 256, 2304], 2304);

        assert_eq!(
            packed,
            [
                Batch {
                    items: vec![
                        ItemRows {
                            item: 0,
                            rows: 0..256,
                        },
                        ItemRows {
                            item: 1,
                            rows: 0..256,
                        },
                    ],
                    rows: 512,
                },
                Batch {
                    items: vec![ItemRows {
                        item: 2,
                        rows: 0..2304,
                    }],
                    rows: 2304,
                }
            ]
        );
    }

    #[test]
    fn starts_a_new_launch_after_filling_long_capacity() {
        let packed = batches([1800, 504, 1], 2304);

        assert_eq!(
            packed,
            [
                Batch {
                    items: vec![
                        ItemRows {
                            item: 0,
                            rows: 0..1800,
                        },
                        ItemRows {
                            item: 1,
                            rows: 0..504,
                        },
                    ],
                    rows: 2304,
                },
                Batch {
                    items: vec![ItemRows {
                        item: 2,
                        rows: 0..1,
                    }],
                    rows: 1,
                }
            ]
        );
    }

    #[test]
    fn splits_oversized_item_and_keeps_order() {
        let packed = batches([256, 2305], 2304);

        assert_eq!(
            packed,
            [
                Batch {
                    items: vec![
                        ItemRows {
                            item: 0,
                            rows: 0..256,
                        },
                        ItemRows {
                            item: 1,
                            rows: 0..2048,
                        },
                    ],
                    rows: 2304,
                },
                Batch {
                    items: vec![ItemRows {
                        item: 1,
                        rows: 2048..2305,
                    }],
                    rows: 257,
                },
            ]
        );
    }

    #[test]
    fn skips_zero_row_items() {
        assert!(batches([0], 16).is_empty());
        assert!(batches([0, 0], 16).is_empty());

        let packed = batches([0, 5], 16);

        assert_eq!(
            packed,
            [Batch {
                items: vec![ItemRows {
                    item: 1,
                    rows: 0..5,
                }],
                rows: 5,
            }]
        );

        let packed = batches([16, 0], 16);

        assert_eq!(
            packed,
            [Batch {
                items: vec![ItemRows {
                    item: 0,
                    rows: 0..16,
                }],
                rows: 16,
            }]
        );
    }

    #[test]
    fn validates_position_table_boundary() {
        validate_positions([&[1119, 1119]], 1120).unwrap();

        let error = validate_positions([&[1120, 0]], 1120).unwrap_err();

        assert!(matches!(error, Error::InvalidInput(_)), "{error:?}");
        assert_eq!(
            error.to_string(),
            "a patch position reaches past the 1120 positions"
        );
    }
}
