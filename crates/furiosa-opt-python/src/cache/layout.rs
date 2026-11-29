//! Packs selected decoder layers into a host slot in the copy groups' order.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

/// Immutable byte layout shared by copiers and host pools.
#[derive(Debug, Eq, Hash, PartialEq)]
pub(super) struct TransferLayout {
    /// Flat ranges of layer indexes, one per logical copy group.
    pub(super) groups: Vec<Range<usize>>,
    /// Selected layers in group and layer order.
    pub(super) layers: Vec<LayerLayout>,
    /// Number of device chips represented in each layer page.
    pub(super) chips: usize,
    /// Number of bytes in each packed host slot.
    pub(super) slot_bytes: usize,
}

impl TransferLayout {
    pub(super) fn intern(
        groups: Vec<Range<usize>>,
        layers: Vec<LayerLayout>,
        chips: usize,
        slot_bytes: usize,
    ) -> Arc<Self> {
        static LAYOUTS: OnceLock<Mutex<HashMap<u64, Vec<Weak<TransferLayout>>>>> = OnceLock::new();
        let candidate = Self {
            groups,
            layers,
            chips,
            slot_bytes,
        };
        let mut hasher = DefaultHasher::new();
        candidate.hash(&mut hasher);
        let hash = hasher.finish();

        let layouts = LAYOUTS.get_or_init(Default::default);
        let mut layouts = layouts.lock().unwrap_or_else(PoisonError::into_inner);
        layouts.retain(|_, candidates| {
            candidates.retain(|layout| layout.strong_count() > 0);
            !candidates.is_empty()
        });
        let candidates = layouts.entry(hash).or_default();
        for layout in candidates.iter().filter_map(Weak::upgrade) {
            if layout.as_ref() == &candidate {
                return layout;
            }
        }

        let layout = Arc::new(candidate);
        candidates.push(Arc::downgrade(&layout));
        layout
    }
}

/// Host byte range and per-chip page size of one packed layer.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct LayerLayout {
    /// Stable model layer ID, indexing the decoder's layer buffers.
    pub(super) id: usize,
    /// Bytes per chip for one block of the layer.
    pub(super) page_bytes: usize,
    /// Byte range occupied by all chips of the layer, in chip order.
    pub(super) host_range: Range<usize>,
}

/// Derive one packed host slot from the decoder's validated formats and the requested copy groups.
pub(super) fn pack(
    mut page_sizes: Vec<usize>,
    groups: &[Vec<usize>],
    chips: usize,
) -> Result<Arc<TransferLayout>, &'static str> {
    if groups.is_empty() || groups.iter().any(Vec::is_empty) || chips == 0 {
        return Err("cache copies require nonempty layer groups and a device with chips");
    }
    let mut slot_bytes: usize = 0;
    let mut packed_layers = Vec::new();
    let mut packed_groups = Vec::with_capacity(groups.len());
    for group in groups {
        let start = packed_layers.len();
        for &id in group {
            let page_bytes = page_sizes
                .get_mut(id)
                .map(std::mem::take)
                .ok_or("cache copy group names an unknown layer")?;
            if page_bytes == 0 {
                return Err("cache copy groups must not repeat a layer");
            }
            if !page_bytes.is_multiple_of(8) {
                return Err("cache layers need eight-byte-aligned pages");
            }
            let end = page_bytes
                .checked_mul(chips)
                .and_then(|bytes| slot_bytes.checked_add(bytes))
                .ok_or("host pool slot size overflows")?;
            packed_layers.push(LayerLayout {
                id,
                page_bytes,
                host_range: slot_bytes..end,
            });
            slot_bytes = end;
        }
        packed_groups.push(start..packed_layers.len());
    }
    Ok(TransferLayout::intern(
        packed_groups,
        packed_layers,
        chips,
        slot_bytes,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_selected_layers_in_route_order() {
        let layout = pack(vec![8, 16, 8, 16], &[vec![3, 0], vec![1]], 2).unwrap();
        let positions = layout
            .layers
            .iter()
            .map(|layer| (layer.id, layer.page_bytes, layer.host_range.clone()))
            .collect::<Vec<_>>();
        assert_eq!(positions, [(3, 16, 0..32), (0, 8, 32..48), (1, 16, 48..80)]);
        assert_eq!(layout.slot_bytes, 80);
        assert_eq!(layout.groups, [0..2, 2..3]);
        assert!(pack(vec![8, 16, 8, 16], &[vec![0], vec![0]], 2).is_err());
        assert!(pack(vec![8, 16, 8, 16], &[vec![4]], 2).is_err());
        assert!(pack(vec![8, 16, 8, 16], &[vec![0], vec![]], 2).is_err());
    }
}
