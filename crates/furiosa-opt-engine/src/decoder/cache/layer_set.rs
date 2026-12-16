//! Ordered model-layer ownership for decoder cache groups.

use std::{io, ops::Range};

/// Ordered global layer indexes owned by one cache group.
///
/// Contiguous ranges cover ordinary decoders; explicit indexes cover architectures whose cache
/// groups interleave across model layers, such as Gemma 4 sliding and full attention.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerSet(LayerSetKind);

#[derive(Clone, Debug, PartialEq, Eq)]
enum LayerSetKind {
    Contiguous(Range<usize>),
    Explicit(Box<[usize]>),
}

impl LayerSet {
    /// Assign every global layer in `layers` to this cache group.
    pub fn contiguous(layers: Range<usize>) -> Self {
        Self(LayerSetKind::Contiguous(layers))
    }

    /// Assign an ordered, non-empty set of global model layers to this cache group.
    pub fn explicit(layers: impl IntoIterator<Item = usize>) -> io::Result<Self> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        let layers = layers.into_iter().collect::<Vec<_>>();
        if layers.is_empty() {
            return Err(invalid("cache layer set must not be empty"));
        }
        if layers.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                "explicit cache layer indexes must be unique and ascending",
            ));
        }
        Ok(Self(LayerSetKind::Explicit(layers.into_boxed_slice())))
    }

    /// Number of layer buffers this group owns.
    pub fn len(&self) -> usize {
        match &self.0 {
            LayerSetKind::Contiguous(layers) => layers.end.saturating_sub(layers.start),
            LayerSetKind::Explicit(layers) => layers.len(),
        }
    }

    /// Whether this set assigns no layer buffers.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterate assigned global layer indexes in model order.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        let mut offset = 0;
        std::iter::from_fn(move || {
            let index = match &self.0 {
                LayerSetKind::Contiguous(layers) => layers
                    .start
                    .checked_add(offset)
                    .filter(|index| *index < layers.end),
                LayerSetKind::Explicit(layers) => layers.get(offset).copied(),
            };
            offset += usize::from(index.is_some());
            index
        })
    }

    /// Intersect with one global stage range and rebase returned indexes to stage-local order.
    pub(super) fn for_stage(&self, stage: Range<usize>) -> Option<Self> {
        match &self.0 {
            LayerSetKind::Contiguous(layers) => {
                let start = layers.start.max(stage.start);
                let end = layers.end.min(stage.end);
                (start < end).then(|| Self::contiguous(start - stage.start..end - stage.start))
            }
            LayerSetKind::Explicit(layers) => {
                let local = layers
                    .iter()
                    .copied()
                    .filter(|layer| stage.contains(layer))
                    .map(|layer| layer - stage.start)
                    .collect::<Vec<_>>();
                (!local.is_empty()).then(|| Self(LayerSetKind::Explicit(local.into_boxed_slice())))
            }
        }
    }
}
