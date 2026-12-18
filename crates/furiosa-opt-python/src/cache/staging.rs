//! Staging layout for coalesced cache copies.

use std::io;
use std::ops::{Deref, DerefMut, Range};

use super::{layout::LayerLayout, queue::TransferPage};

struct LayerPageRoute {
    host_offset: usize,
    layer: usize,
    block: u32,
    page: usize,
    page_bytes: usize,
}

#[derive(Debug, Eq, PartialEq)]
/// One layer page's source buffer range and destination range in a chip's stage buffer.
pub(super) struct Item {
    /// Index of the source page in the transfer batch.
    pub(super) page: usize,
    /// Index of the layer in the copier.
    pub(super) layer: usize,
    /// Bytes copied for this page on one chip.
    pub(super) page_bytes: usize,
    /// Offset of the page in its host buffer.
    pub(super) host_offset: usize,
    /// Range reserved for this page in each chip's stage buffer.
    pub(super) stage: Range<usize>,
}

impl Item {
    /// Copy every chip's share from a host buffer into its stage range.
    pub(super) fn place<S: DerefMut<Target = [u8]>>(
        &self,
        stages: &mut [S],
        host: &[u8],
    ) -> io::Result<()> {
        let source = host
            .get(self.host_range(stages.len())?)
            .ok_or_else(|| io::Error::other("cache staging host buffer is too small"))?;
        for (stage, source) in stages.iter_mut().zip(source.chunks_exact(self.page_bytes)) {
            let destination = stage
                .deref_mut()
                .get_mut(self.stage.clone())
                .ok_or_else(|| io::Error::other("cache staging buffer is too small"))?;
            destination.copy_from_slice(source);
        }
        Ok(())
    }

    /// Copy every chip's stage range back into its share of a host buffer.
    pub(super) fn take<S: Deref<Target = [u8]>>(
        &self,
        stages: &[S],
        host: &mut [u8],
    ) -> io::Result<()> {
        let destination = host
            .get_mut(self.host_range(stages.len())?)
            .ok_or_else(|| io::Error::other("cache staging host buffer is too small"))?;
        for (stage, destination) in stages
            .iter()
            .zip(destination.chunks_exact_mut(self.page_bytes))
        {
            let source = stage
                .deref()
                .get(self.stage.clone())
                .ok_or_else(|| io::Error::other("cache staging buffer is too small"))?;
            destination.copy_from_slice(source);
        }
        Ok(())
    }

    /// Return this item's all-chip byte range within the concatenated host page.
    fn host_range(&self, chips: usize) -> io::Result<Range<usize>> {
        if self.page_bytes == 0 {
            return Err(io::Error::other("cache staging page has no bytes"));
        }
        let bytes = self
            .page_bytes
            .checked_mul(chips)
            .ok_or_else(|| io::Error::other("cache staging host page size overflows"))?;
        let end = self
            .host_offset
            .checked_add(bytes)
            .ok_or_else(|| io::Error::other("cache staging host page end overflows"))?;
        Ok(self.host_offset..end)
    }
}

#[derive(Debug, Eq, PartialEq)]
/// Adjacent bytes copied between one layer's stage and device buffers.
pub(super) struct Segment {
    /// Index of the layer in the copier.
    pub(super) layer: usize,
    /// Contiguous range in each chip's stage buffer.
    pub(super) stage: Range<usize>,
    /// Contiguous byte range in the layer's device buffer.
    pub(super) device: Range<usize>,
}

#[derive(Debug, Eq, PartialEq)]
/// Coalesced copy layout shared by every chip in the device topology.
pub(super) struct Layout {
    /// Individual pages used to gather from or scatter to host buffers.
    pub(super) items: Vec<Item>,
    /// Contiguous layer ranges submitted to PDMA.
    pub(super) segments: Vec<Segment>,
    /// Total bytes required for one chip's stage buffer.
    pub(super) bytes: usize,
}

impl Layout {
    /// Build per-chip stage ranges and merge device-adjacent pages within each layer.
    pub(super) fn new(
        pages: &[TransferPage],
        groups: &[Range<usize>],
        layers: &[LayerLayout],
        loading: bool,
        layer_id: Option<usize>,
    ) -> io::Result<Self> {
        let mut routes = Vec::new();
        for (page, transfer) in pages.iter().enumerate() {
            for &(group, block) in &transfer.routes {
                let group_layers = groups
                    .get(group)
                    .ok_or_else(|| io::Error::other("cache staging names an unknown group"))?;
                for layer in group_layers.clone() {
                    let layout = layers
                        .get(layer)
                        .ok_or_else(|| io::Error::other("cache staging names an unknown layer"))?;
                    if layer_id.is_some_and(|selected| selected != layout.id) {
                        continue;
                    }
                    routes.push(LayerPageRoute {
                        host_offset: layout.host_range.start,
                        layer,
                        block,
                        page,
                        page_bytes: layout.page_bytes,
                    });
                }
            }
        }
        routes.sort_unstable_by_key(|route| (route.host_offset, route.block, route.layer));
        if loading
            && routes
                .windows(2)
                .any(|pair| pair[0].layer == pair[1].layer && pair[0].block == pair[1].block)
        {
            return Err(io::Error::other(
                "cache staging routes a device layer page more than once",
            ));
        }

        let mut bytes = 0usize;
        let mut items = Vec::with_capacity(routes.len());
        let mut segments: Vec<Segment> = Vec::new();
        for route in routes {
            let LayerPageRoute {
                host_offset,
                layer,
                block,
                page,
                page_bytes,
            } = route;
            let end = bytes
                .checked_add(page_bytes)
                .ok_or_else(|| io::Error::other("cache staging size overflows"))?;
            let device_start = usize::try_from(block)
                .map_err(io::Error::other)?
                .checked_mul(page_bytes)
                .ok_or_else(|| io::Error::other("cache staging device offset overflows"))?;
            let device_end = device_start
                .checked_add(page_bytes)
                .ok_or_else(|| io::Error::other("cache staging device end overflows"))?;
            let item = Item {
                page,
                layer,
                page_bytes,
                host_offset,
                stage: bytes..end,
            };
            match segments.last_mut() {
                Some(last)
                    if last.layer == layer
                        && last.stage.end == item.stage.start
                        && last.device.end == device_start =>
                {
                    last.stage.end = end;
                    last.device.end = device_end;
                }
                _ => segments.push(Segment {
                    layer,
                    stage: item.stage.clone(),
                    device: device_start..device_end,
                }),
            }
            bytes = end;
            items.push(item);
        }
        // Gather or scatter each host page under one lock, across all routed layers.
        items.sort_unstable_by_key(|item| (item.page, item.stage.start));
        Ok(Self {
            items,
            segments,
            bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{BufferAccess, HostBuffer as PyHostBuffer};
    use furiosa_opt_engine::decoder::PageFormat;
    use furiosa_opt_std::prelude::HostBuffer;
    use std::sync::{Arc, Mutex};

    fn format(page_bytes: usize) -> PageFormat {
        PageFormat::contiguous(vec![1, page_bytes], 1).unwrap()
    }

    fn page(buffer_index: usize, routes: Vec<(usize, u32)>) -> TransferPage {
        TransferPage {
            buffer_index,
            buffer: PyHostBuffer::from_shared(
                Arc::new(Mutex::new(HostBuffer::from_vec(vec![0; 32]))),
                0..32,
                Some(Arc::new(BufferAccess::default())),
            ),
            routes,
        }
    }

    #[test]
    /// Routes host pages into stage buffers and merges adjacent device pages.
    fn lays_out_layer_pages_and_merges_adjacent_device_ranges() {
        let pages = [page(3, vec![(0, 4), (1, 10)]), page(5, vec![(0, 5)])];
        let groups = [0..1, 1..2];
        let layers = [
            LayerLayout {
                id: 0,
                page_bytes: 4,
                format: format(4),
                host_range: 0..8,
            },
            LayerLayout {
                id: 1,
                page_bytes: 8,
                format: format(8),
                host_range: 16..32,
            },
        ];

        let layout = Layout::new(&pages, &groups, &layers, true, None).unwrap();

        assert_eq!(layout.bytes, 16);
        assert_eq!(
            layout.items,
            [
                Item {
                    page: 0,
                    layer: 0,
                    page_bytes: 4,
                    host_offset: 0,
                    stage: 0..4,
                },
                Item {
                    page: 0,
                    layer: 1,
                    page_bytes: 8,
                    host_offset: 16,
                    stage: 8..16,
                },
                Item {
                    page: 1,
                    layer: 0,
                    page_bytes: 4,
                    host_offset: 0,
                    stage: 4..8,
                },
            ]
        );
        assert_eq!(
            layout.segments,
            [
                Segment {
                    layer: 0,
                    stage: 0..8,
                    device: 16..24,
                },
                Segment {
                    layer: 1,
                    stage: 8..16,
                    device: 80..88,
                },
            ]
        );

        let layer_layout = Layout::new(&pages, &groups, &layers, true, Some(1)).unwrap();
        assert_eq!(layer_layout.bytes, 8);
        assert_eq!(
            layer_layout
                .items
                .iter()
                .map(|item| item.layer)
                .collect::<Vec<_>>(),
            [1]
        );
        assert_eq!(layer_layout.items[0].host_offset, 16);
    }

    #[test]
    /// Rejects a repeated destination page in the transfer routes.
    fn rejects_duplicate_device_layer_pages() {
        let pages = [page(0, vec![(0, 7)]), page(1, vec![(0, 7)])];
        let error = Layout::new(
            &pages,
            &[0..1],
            &[LayerLayout {
                id: 0,
                page_bytes: 8,
                format: format(8),
                host_range: 0..16,
            }],
            true,
            None,
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "cache staging routes a device layer page more than once"
        );
    }

    #[test]
    /// The complete routed request occupies one stage, even beyond the former window size.
    fn whole_request_staging_keeps_one_contiguous_segment() {
        let page_bytes = 128 << 20;
        let pages = [
            page(0, vec![(0, 0)]),
            page(1, vec![(0, 1)]),
            page(2, vec![(0, 2)]),
        ];
        let layout = Layout::new(
            &pages,
            &[0..1],
            &[LayerLayout {
                id: 0,
                page_bytes,
                format: format(page_bytes),
                host_range: 0..page_bytes,
            }],
            true,
            None,
        )
        .unwrap();

        assert_eq!(layout.bytes, 3 * page_bytes);
        assert_eq!(
            layout.segments,
            [Segment {
                layer: 0,
                stage: 0..3 * page_bytes,
                device: 0..3 * page_bytes,
            }]
        );
    }

    #[test]
    /// Copies distinct E4M3 page codes byte-for-byte without swapping pages or chip slices.
    fn places_and_takes_fp8_page_bytes_unchanged() {
        let pages = [page(0, vec![(0, 3)]), page(1, vec![(0, 4)])];
        let layout = Layout::new(
            &pages,
            &[0..2],
            &[
                LayerLayout {
                    id: 0,
                    page_bytes: 2,
                    format: PageFormat::fp8_e4m3(vec![1, 2]).unwrap(),
                    host_range: 0..4,
                },
                LayerLayout {
                    id: 1,
                    page_bytes: 2,
                    format: format(2),
                    host_range: 4..8,
                },
            ],
            true,
            None,
        )
        .unwrap();
        let buffers = [
            [0x38, 0xb8, 0x30, 0xb0, 0x40, 0xc0, 0x20, 0xa0],
            [0x3c, 0xbc, 0x34, 0xb4, 0x44, 0xc4, 0x24, 0xa4],
        ];
        let mut stages = [vec![0; layout.bytes], vec![0; layout.bytes]];

        for item in &layout.items {
            item.place(&mut stages, &buffers[item.page]).unwrap();
        }

        assert_eq!(
            stages,
            [
                vec![0x38, 0xb8, 0x3c, 0xbc, 0x40, 0xc0, 0x44, 0xc4],
                vec![0x30, 0xb0, 0x34, 0xb4, 0x20, 0xa0, 0x24, 0xa4]
            ]
        );

        let mut restored = [[0; 8]; 2];
        for item in &layout.items {
            item.take(&stages, &mut restored[item.page]).unwrap();
        }
        assert_eq!(restored, buffers);
    }

    #[test]
    /// Orders staging pages by device block while preserving disjoint ranges.
    fn sorts_host_pages_by_device_block_and_keeps_gaps_separate() {
        let pages = [
            page(0, vec![(0, 8)]),
            page(1, vec![(0, 4)]),
            page(2, vec![(0, 5)]),
            page(3, vec![(0, 7)]),
        ];
        let layout = Layout::new(
            &pages,
            &[0..1],
            &[LayerLayout {
                id: 0,
                page_bytes: 4,
                format: format(4),
                host_range: 0..8,
            }],
            true,
            None,
        )
        .unwrap();

        assert_eq!(
            layout
                .items
                .iter()
                .map(|item| item.page)
                .collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        let mut staged = layout.items.iter().collect::<Vec<_>>();
        staged.sort_unstable_by_key(|item| item.stage.start);
        assert_eq!(
            staged.iter().map(|item| item.page).collect::<Vec<_>>(),
            [1, 2, 3, 0]
        );
        assert_eq!(
            layout.segments,
            [
                Segment {
                    layer: 0,
                    stage: 0..8,
                    device: 16..24,
                },
                Segment {
                    layer: 0,
                    stage: 8..16,
                    device: 28..36,
                },
            ]
        );
    }
}
