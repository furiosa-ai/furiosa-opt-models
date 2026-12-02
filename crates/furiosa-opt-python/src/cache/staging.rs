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

    fn in_window(&self, start: usize, end: usize) -> io::Result<Self> {
        if self.stage.start < start || self.stage.end > end {
            return Err(io::Error::other("cache staging window splits a layer page"));
        }
        Ok(Self {
            page: self.page,
            layer: self.layer,
            page_bytes: self.page_bytes,
            host_offset: self.host_offset,
            stage: self.stage.start - start..self.stage.end - start,
        })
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
/// One bounded stage-buffer window and its page and device ranges.
pub(super) struct Window {
    pub(super) items: Vec<Item>,
    pub(super) segments: Vec<Segment>,
    pub(super) bytes: usize,
}

#[derive(Debug)]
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
        Ok(Self {
            items,
            segments,
            bytes,
        })
    }

    /// Split the packed stage layout at layer-page boundaries within the allocation limit.
    pub(super) fn window_ranges(&self, max_bytes: usize) -> io::Result<Vec<Range<usize>>> {
        if max_bytes == 0 {
            return Err(io::Error::other("cache staging window must contain bytes"));
        }

        let mut ranges = Vec::new();
        let mut window_start = 0;
        let mut cursor = 0;
        for item in &self.items {
            if item.stage.start != cursor || item.stage.end <= item.stage.start {
                return Err(io::Error::other(
                    "cache staging items do not form a packed layout",
                ));
            }
            let item_bytes = item.stage.end - item.stage.start;
            if item_bytes > max_bytes {
                return Err(io::Error::other(
                    "one cache staging page exceeds the allocation limit",
                ));
            }
            if cursor - window_start + item_bytes > max_bytes {
                ranges.push(window_start..cursor);
                window_start = cursor;
            }
            cursor = item.stage.end;
        }
        if cursor != self.bytes {
            return Err(io::Error::other(
                "cache staging items do not cover the layout",
            ));
        }
        if window_start < cursor {
            ranges.push(window_start..cursor);
        }

        Ok(ranges)
    }

    /// Build one bounded window, keeping only this window's page and device metadata alive.
    pub(super) fn window(&self, range: Range<usize>) -> io::Result<Window> {
        if range.start >= range.end || range.end > self.bytes {
            return Err(io::Error::other("cache staging window is out of bounds"));
        }
        let first_item = self
            .items
            .partition_point(|item| item.stage.end <= range.start);
        let mut window_items = self.items[first_item..]
            .iter()
            .take_while(|item| item.stage.start < range.end)
            .map(|item| item.in_window(range.start, range.end))
            .collect::<io::Result<Vec<_>>>()?;
        window_items.sort_unstable_by_key(|item| (item.page, item.stage.start));

        let first_segment = self
            .segments
            .partition_point(|segment| segment.stage.end <= range.start);
        let mut window_segments = Vec::new();
        for segment in self.segments[first_segment..]
            .iter()
            .take_while(|segment| segment.stage.start < range.end)
        {
            let start = segment.stage.start.max(range.start);
            let end = segment.stage.end.min(range.end);
            let device_start = segment
                .device
                .start
                .checked_add(start - segment.stage.start)
                .ok_or_else(|| io::Error::other("cache staging device offset overflows"))?;
            let device_end = device_start
                .checked_add(end - start)
                .ok_or_else(|| io::Error::other("cache staging device end overflows"))?;
            window_segments.push(Segment {
                layer: segment.layer,
                stage: start - range.start..end - range.start,
                device: device_start..device_end,
            });
        }
        let mut segment_cursor = 0;
        for segment in &window_segments {
            if segment.stage.start != segment_cursor {
                return Err(io::Error::other("cache staging window has unrouted bytes"));
            }
            segment_cursor = segment.stage.end;
        }
        if segment_cursor != range.end - range.start {
            return Err(io::Error::other("cache staging window has unrouted bytes"));
        }

        Ok(Window {
            items: window_items,
            segments: window_segments,
            bytes: range.end - range.start,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{BufferAccess, HostBuffer as PyHostBuffer};
    use furiosa_opt_std::prelude::HostBuffer;
    use std::sync::{Arc, Mutex};

    fn page(buffer_index: usize, routes: Vec<(usize, u32)>) -> TransferPage {
        TransferPage {
            buffer_index,
            allocation_index: buffer_index,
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
                host_range: 0..8,
            },
            LayerLayout {
                id: 1,
                page_bytes: 8,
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
                    page: 1,
                    layer: 0,
                    page_bytes: 4,
                    host_offset: 0,
                    stage: 4..8,
                },
                Item {
                    page: 0,
                    layer: 1,
                    page_bytes: 8,
                    host_offset: 16,
                    stage: 8..16,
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
    /// Gathers and restores each chip's slice of the host pages.
    fn places_and_takes_each_chip_layer_page() {
        let pages = [page(0, vec![(0, 3)]), page(1, vec![(0, 4)])];
        let layout = Layout::new(
            &pages,
            &[0..2],
            &[
                LayerLayout {
                    id: 0,
                    page_bytes: 2,
                    host_range: 0..4,
                },
                LayerLayout {
                    id: 1,
                    page_bytes: 2,
                    host_range: 4..8,
                },
            ],
            true,
            None,
        )
        .unwrap();
        let buffers = [
            [10, 11, 12, 13, 20, 21, 22, 23],
            [30, 31, 32, 33, 40, 41, 42, 43],
        ];
        let mut stages = [vec![0; layout.bytes], vec![0; layout.bytes]];

        for item in &layout.items {
            item.place(&mut stages, &buffers[item.page]).unwrap();
        }

        assert_eq!(
            stages,
            [
                vec![10, 11, 30, 31, 20, 21, 40, 41],
                vec![12, 13, 32, 33, 22, 23, 42, 43]
            ]
        );

        let mut restored = [[0; 8]; 2];
        for item in &layout.items {
            item.take(&stages, &mut restored[item.page]).unwrap();
        }
        assert_eq!(restored, buffers);
    }

    #[test]
    /// Splits the packed transfer into bounded windows without changing page bytes or routes.
    fn bounded_windows_round_trip_pages_and_clip_device_segments() {
        let pages = [
            page(0, vec![(0, 0)]),
            page(1, vec![(0, 1)]),
            page(2, vec![(0, 3)]),
            page(3, vec![(0, 5)]),
        ];
        let layout = Layout::new(
            &pages,
            &[0..1],
            &[LayerLayout {
                id: 0,
                page_bytes: 4,
                host_range: 0..8,
            }],
            true,
            None,
        )
        .unwrap();
        let ranges = layout.window_ranges(8).unwrap();
        let windows = ranges
            .into_iter()
            .map(|range| layout.window(range).unwrap())
            .collect::<Vec<_>>();

        assert_eq!(
            windows
                .iter()
                .map(|window| window.bytes)
                .collect::<Vec<_>>(),
            [8, 8]
        );
        assert_eq!(
            windows[0].segments,
            [Segment {
                layer: 0,
                stage: 0..8,
                device: 0..8,
            }]
        );
        assert_eq!(
            windows[1].segments,
            [
                Segment {
                    layer: 0,
                    stage: 0..4,
                    device: 12..16,
                },
                Segment {
                    layer: 0,
                    stage: 4..8,
                    device: 20..24,
                },
            ]
        );
        assert!(layout.window_ranges(3).is_err());

        let buffers = [
            [10, 11, 20, 21, 30, 31, 40, 41],
            [12, 13, 22, 23, 32, 33, 42, 43],
            [14, 15, 24, 25, 34, 35, 44, 45],
            [16, 17, 26, 27, 36, 37, 46, 47],
        ];
        let mut restored = [[0; 8]; 4];
        for window in windows {
            let mut stages = [vec![0; window.bytes], vec![0; window.bytes]];
            for item in &window.items {
                item.place(&mut stages, &buffers[item.page]).unwrap();
            }
            for item in &window.items {
                item.take(&stages, &mut restored[item.page]).unwrap();
            }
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
