//! Packs selected decoder layers into a host buffer in the copy groups' order.

use furiosa_opt_engine::decoder::PageFormat;
use std::ops::Range;
use std::sync::Arc;

/// Immutable byte layout used by copiers.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct TransferLayout {
    /// Flat ranges of layer indexes, one per logical copy group.
    pub(super) groups: Vec<Range<usize>>,
    /// Selected layers in group and layer order.
    pub(super) layers: Vec<LayerLayout>,
    /// Number of device chips represented in each layer page.
    pub(super) chips: usize,
    /// Number of bytes in each packed host buffer.
    pub(super) buffer_bytes: usize,
}

/// Host byte range and per-chip page size of one packed layer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct LayerLayout {
    /// Stable model layer ID, indexing the decoder's layer buffers.
    pub(super) id: usize,
    /// Bytes per chip for one block of the layer.
    pub(super) page_bytes: usize,
    /// Page encoding and K/V scale convention copied with the opaque page bytes.
    pub(super) format: PageFormat,
    /// Byte range occupied by all chips of the layer, in chip order.
    pub(super) host_range: Range<usize>,
}

/// The per-layer inputs needed to pack one host buffer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct LayerPageSpec {
    pub(super) page_bytes: usize,
    pub(super) format: PageFormat,
}

/// Derive one packed host buffer from validated formats and requested copy groups.
pub(super) fn pack(
    mut layers: Vec<Option<LayerPageSpec>>,
    groups: &[Vec<usize>],
    chips: usize,
) -> Result<Arc<TransferLayout>, &'static str> {
    if groups.is_empty() || groups.iter().any(Vec::is_empty) || chips == 0 {
        return Err("cache copies require nonempty layer groups and a device with chips");
    }
    let mut buffer_bytes: usize = 0;
    let mut packed_layers = Vec::new();
    let mut packed_groups = Vec::with_capacity(groups.len());
    for group in groups {
        let start = packed_layers.len();
        for &id in group {
            let LayerPageSpec { page_bytes, format } = layers
                .get_mut(id)
                .ok_or("cache copy group names an unknown layer")?
                .take()
                .ok_or("cache copy groups must not repeat a layer")?;
            if page_bytes == 0 {
                return Err("cache copy pages must not be empty");
            }
            if !page_bytes.is_multiple_of(8) {
                return Err("cache layers need eight-byte-aligned pages");
            }
            let end = page_bytes
                .checked_mul(chips)
                .and_then(|bytes| buffer_bytes.checked_add(bytes))
                .ok_or("host buffer size overflows")?;
            packed_layers.push(LayerLayout {
                id,
                page_bytes,
                format,
                host_range: buffer_bytes..end,
            });
            buffer_bytes = end;
        }
        packed_groups.push(start..packed_layers.len());
    }
    Ok(Arc::new(TransferLayout {
        groups: packed_groups,
        layers: packed_layers,
        chips,
        buffer_bytes,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_selected_layers_in_route_order() {
        let layers = vec![8, 16, 8, 16]
            .into_iter()
            .map(|page_bytes| {
                Some(LayerPageSpec {
                    page_bytes,
                    format: PageFormat::contiguous(vec![1, page_bytes], 1).unwrap(),
                })
            })
            .collect();
        let layout = pack(layers, &[vec![3, 0], vec![1]], 2).unwrap();
        let positions = layout
            .layers
            .iter()
            .map(|layer| (layer.id, layer.page_bytes, layer.host_range.clone()))
            .collect::<Vec<_>>();
        assert_eq!(positions, [(3, 16, 0..32), (0, 8, 32..48), (1, 16, 48..80)]);
        assert_eq!(layout.buffer_bytes, 80);
        assert_eq!(layout.groups, [0..2, 2..3]);
        let layers = || {
            vec![8, 16, 8, 16]
                .into_iter()
                .map(|page_bytes| {
                    Some(LayerPageSpec {
                        page_bytes,
                        format: PageFormat::contiguous(vec![1, page_bytes], 1).unwrap(),
                    })
                })
                .collect()
        };
        assert!(pack(layers(), &[vec![0], vec![0]], 2).is_err());
        assert!(pack(layers(), &[vec![4]], 2).is_err());
        assert!(pack(layers(), &[vec![0], vec![]], 2).is_err());
        assert_eq!(
            pack(
                vec![Some(LayerPageSpec {
                    page_bytes: 0,
                    format: PageFormat::contiguous(vec![1, 8], 1).unwrap(),
                })],
                &[vec![0]],
                2,
            )
            .unwrap_err(),
            "cache copy pages must not be empty"
        );
    }

    #[test]
    fn carries_fp8_encoding_with_selected_page_bytes() {
        let layers = vec![
            Some(LayerPageSpec {
                page_bytes: 8,
                format: PageFormat::contiguous(vec![1, 8], 1).unwrap(),
            }),
            Some(LayerPageSpec {
                page_bytes: 8,
                format: PageFormat::fp8_e4m3(vec![1, 8]).unwrap(),
            }),
        ];
        let layout = pack(layers, &[vec![1, 0]], 1).unwrap();
        assert_eq!(layout.layers[0].id, 1);
        assert_eq!(layout.layers[0].page_bytes, 8);
        assert_eq!(
            layout.layers[0].format.encoding,
            furiosa_opt_engine::decoder::Encoding::Fp8E4M3UnitScale
        );
        assert_eq!(layout.layers[1].id, 0);
        assert_eq!(
            layout.layers[1].format.encoding,
            furiosa_opt_engine::decoder::Encoding::Native
        );
        assert_eq!(layout.buffer_bytes, 16);
    }
}
