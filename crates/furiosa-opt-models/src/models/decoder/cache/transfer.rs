//! Whole cache entries packed into host pages, independently of framework keys and scheduling.

use super::{Cache, Spec, Window};
use crate::Error;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Group {
    spec: Spec,
    count: usize,
    ranges: Vec<(usize, usize)>,
}

/// One entry of every selected cache, in group/layer/chip order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    groups: Vec<Group>,
    bytes: usize,
    chips: usize,
}

/// A host page and the `(group, device entry)` routes whose layers it holds.
#[derive(Clone, Debug)]
pub struct Route {
    pub page: i64,
    pub entries: Vec<(i64, i64)>,
}

/// One model layer's entry, used to fence an earlier transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub group: usize,
    pub layer: usize,
    pub entry: usize,
}

/// One native layer slice and its byte range in the complete host allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Copy {
    pub key: Key,
    pub layer_index: usize,
    pub host: Range<usize>,
}

impl Layout {
    /// Describe entries without allocating them, including windowed and recurrent specs.
    pub fn new(specs: &[Spec], counts: &[usize], chips: usize) -> Result<Self, Error> {
        if specs.is_empty() || specs.len() != counts.len() || chips == 0 {
            return Err(invalid(
                "cache pages need specs, entry counts and a positive chip count",
            ));
        }
        let mut groups = Vec::with_capacity(specs.len());
        let mut bytes = 0usize;
        for (spec, &count) in specs.iter().zip(counts) {
            spec.admit(count)?;
            let size = spec
                .entry_bytes()
                .checked_mul(chips)
                .ok_or_else(|| invalid("cache page size overflows usize"))?;
            let mut seen = BTreeSet::new();
            let mut ranges = Vec::with_capacity(spec.layers().len());
            for &layer in spec.layers() {
                if !seen.insert(layer) {
                    return Err(invalid("one cache group repeats a model layer"));
                }
                ranges.push((bytes, size));
                bytes = bytes
                    .checked_add(size)
                    .ok_or_else(|| invalid("cache page size overflows usize"))?;
            }
            groups.push(Group {
                spec: spec.clone(),
                count,
                ranges,
            });
        }
        Ok(Self {
            groups,
            bytes,
            chips,
        })
    }

    /// Describe distinct cache objects; their entry counts may differ.
    pub fn of(caches: &[&Cache], chips: usize) -> Result<Self, Error> {
        let mut seen = BTreeSet::new();
        for cache in caches {
            if !seen.insert(std::ptr::from_ref(*cache).addr()) {
                return Err(invalid(
                    "cache page groups must name distinct cache objects",
                ));
            }
        }
        let specs = caches
            .iter()
            .map(|cache| cache.spec().clone())
            .collect::<Vec<_>>();
        let counts = caches.iter().map(|cache| cache.count()).collect::<Vec<_>>();
        Self::new(&specs, &counts, chips)
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn chips(&self) -> usize {
        self.chips
    }
    pub fn ranges(&self) -> Vec<Vec<(usize, usize)>> {
        self.groups
            .iter()
            .map(|group| group.ranges.clone())
            .collect()
    }

    /// The byte meaning of a page, excluding allocation addresses and capacities.
    pub fn fingerprint(&self) -> Result<String, Error> {
        #[derive(Serialize)]
        struct GroupSignature<'a> {
            block_size: Option<usize>,
            entry_bytes: usize,
            layers: Vec<(usize, (usize, usize))>,
            window: Option<&'a str>,
            window_width: Option<usize>,
        }
        #[derive(Serialize)]
        struct Signature<'a> {
            chips: usize,
            format: usize,
            groups: Vec<GroupSignature<'a>>,
        }
        let groups = self
            .groups
            .iter()
            .map(|group| {
                let (block_size, window, window_width) = match &group.spec {
                    Spec::Paged {
                        block_size, window, ..
                    } => {
                        let (name, width) = match window {
                            Window::Full => ("Full", None),
                            Window::Sliding(width) => ("Sliding", Some(*width)),
                            Window::Chunked(width) => ("Chunked", Some(*width)),
                        };
                        (Some(*block_size), Some(name), width)
                    }
                    Spec::Recurrent { .. } => (None, None, None),
                };
                GroupSignature {
                    block_size,
                    entry_bytes: group.spec.entry_bytes(),
                    layers: group
                        .spec
                        .layers()
                        .iter()
                        .copied()
                        .zip(group.ranges.iter().copied())
                        .collect(),
                    window,
                    window_width,
                }
            })
            .collect();
        let bytes = serde_json::to_vec(&Signature {
            chips: self.chips,
            format: 1,
            groups,
        })
        .map_err(|error| invalid(&error.to_string()))?;
        let hash = Sha256::digest(bytes);
        Ok(hash[..12]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect())
    }

    /// Validate every route before slicing memory or submitting a native transfer.
    pub fn plan(
        &self,
        routes: &[Route],
        pages: usize,
        loading: bool,
        layer: Option<usize>,
    ) -> Result<Vec<Copy>, Error> {
        let mut copies = Vec::new();
        let mut device_writes = BTreeSet::new();
        let mut host_writes = BTreeSet::new();
        for route in routes {
            let page = usize::try_from(route.page)
                .ok()
                .filter(|&page| page < pages)
                .ok_or_else(|| invalid("host page is outside the pool"))?;
            let start = page
                .checked_mul(self.bytes)
                .ok_or_else(|| invalid("host page offset overflows usize"))?;
            if route.entries.is_empty() {
                return Err(invalid("a host page needs at least one cache route"));
            }
            let mut groups = BTreeSet::new();
            for &(group, entry) in &route.entries {
                let group_index = usize::try_from(group)
                    .ok()
                    .filter(|&group| group < self.groups.len())
                    .ok_or_else(|| invalid("page route names an unknown cache group"))?;
                if !groups.insert(group_index) {
                    return Err(invalid("a host page route repeats a cache group"));
                }
                let group = &self.groups[group_index];
                let entry = usize::try_from(entry)
                    .ok()
                    .filter(|&entry| entry < group.count)
                    .ok_or_else(|| invalid("page route names an entry outside the cache"))?;
                for (layer_index, (&id, &(offset, size))) in
                    group.spec.layers().iter().zip(&group.ranges).enumerate()
                {
                    if layer.is_some_and(|selected| selected != id) {
                        continue;
                    }
                    let key = Key {
                        group: group_index,
                        layer: id,
                        entry,
                    };
                    if loading && !device_writes.insert((key.group, key.layer, key.entry)) {
                        return Err(invalid("a cache load writes the same layer entry twice"));
                    }
                    if !loading && !host_writes.insert((page, offset)) {
                        return Err(invalid("a cache store writes the same host layer twice"));
                    }
                    let begin = start
                        .checked_add(offset)
                        .ok_or_else(|| invalid("host page offset overflows usize"))?;
                    let end = begin
                        .checked_add(size)
                        .ok_or_else(|| invalid("host page offset overflows usize"))?;
                    copies.push(Copy {
                        key,
                        layer_index,
                        host: begin..end,
                    });
                }
            }
        }
        if layer.is_some() && copies.is_empty() {
            return Err(invalid(
                "cache page routes do not contain the selected layer",
            ));
        }
        Ok(copies)
    }
}

/// Page geometry used by a native host allocation.
#[derive(Clone, Copy, Debug)]
pub struct Pages {
    bytes: usize,
    count: usize,
    total: usize,
}

impl Pages {
    pub fn new(bytes: usize, count: usize) -> Result<Self, Error> {
        if bytes == 0 || count == 0 {
            return Err(invalid("host pages need positive byte size and count"));
        }
        if bytes > 64 << 20 {
            return Err(invalid("each host page must be at most 64 MiB"));
        }
        let total = bytes
            .checked_mul(count)
            .ok_or_else(|| invalid("host allocation size overflows usize"))?;
        Ok(Self {
            bytes,
            count,
            total,
        })
    }
    pub fn range(&self, page: usize) -> Result<Range<usize>, Error> {
        if page >= self.count {
            return Err(invalid("host page is outside the pool"));
        }
        let start = page
            .checked_mul(self.bytes)
            .ok_or_else(|| invalid("host page start overflows usize"))?;
        let end = page
            .checked_add(1)
            .and_then(|page| page.checked_mul(self.bytes))
            .ok_or_else(|| invalid("host page end overflows usize"))?;
        if end > self.total {
            return Err(invalid("host page exceeds the pool allocation"));
        }
        Ok(start..end)
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn total(&self) -> usize {
        self.total
    }
    pub fn for_budget(bytes: usize, budget: usize) -> Result<usize, Error> {
        if bytes == 0 || budget == 0 {
            return Err(invalid("host page size and budget must be positive"));
        }
        Ok(budget / bytes)
    }
}

pub enum ClaimError<E> {
    Closed,
    Busy,
    Transfer(E),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordError {
    Closed,
}

/// Submitted entry claims; callers supply the native completion operation.
pub struct Pending<T> {
    running: HashMap<Key, T>,
    closed: bool,
}

impl<T> Default for Pending<T> {
    fn default() -> Self {
        Self {
            running: HashMap::new(),
            closed: false,
        }
    }
}

impl<T: Clone> Pending<T> {
    pub fn check<E>(
        &self,
        copies: &[Copy],
        identity: impl Fn(&T) -> usize,
        mut done: impl FnMut(&T) -> Result<bool, E>,
    ) -> Result<(), ClaimError<E>> {
        if self.closed {
            return Err(ClaimError::Closed);
        }
        let mut seen = BTreeSet::new();
        for copy in copies {
            if let Some(previous) = self.running.get(&copy.key) {
                if seen.insert(identity(previous))
                    && !done(previous).map_err(ClaimError::Transfer)?
                {
                    return Err(ClaimError::Busy);
                }
            }
        }
        Ok(())
    }
    pub fn record(&mut self, copies: &[Copy], transfer: T) -> Result<(), RecordError> {
        if self.closed {
            return Err(RecordError::Closed);
        }
        for copy in copies {
            self.running.insert(copy.key, transfer.clone());
        }
        Ok(())
    }
    pub fn close(&mut self, identity: impl Fn(&T) -> usize) -> Vec<T> {
        self.closed = true;
        let mut seen = BTreeSet::new();
        std::mem::take(&mut self.running)
            .into_values()
            .filter(|transfer| seen.insert(identity(transfer)))
            .collect()
    }
}

fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn paged(layers: &[usize], window: Window) -> Spec {
        Spec::Paged {
            layers: layers.to_vec(),
            block_size: 2,
            block_bytes: 8,
            window,
        }
    }

    #[test]
    fn maps_all_specs_with_independent_counts_and_sparse_layer_ids() {
        for window in [Window::Full, Window::Sliding(3), Window::Chunked(3)] {
            let layout = Layout::new(
                &[
                    paged(&[3, 0], window),
                    Spec::Recurrent {
                        layers: vec![2],
                        state_bytes: 16,
                    },
                ],
                &[2, 4],
                2,
            )
            .unwrap();
            assert_eq!(
                layout.ranges(),
                vec![vec![(0, 16), (16, 16)], vec![(32, 32)]]
            );
            let route = Route {
                page: 1,
                entries: vec![(1, 3), (0, 1)],
            };
            let plan = layout.plan(&[route], 2, true, None).unwrap();
            assert_eq!(
                plan.iter()
                    .map(|copy| (copy.key.layer, copy.host.clone()))
                    .collect::<Vec<_>>(),
                vec![(2, 96..128), (3, 64..80), (0, 80..96)]
            );
        }
    }

    #[test]
    fn validates_the_complete_route_before_a_caller_submits() {
        let layout = Layout::new(&[paged(&[3, 0], Window::Full)], &[4], 1).unwrap();
        let bad = [
            (-1, vec![(0, 0)]),
            (2, vec![(0, 0)]),
            (0, vec![(-1, 0)]),
            (0, vec![(1, 0)]),
            (0, vec![(0, -1)]),
            (0, vec![(0, 4)]),
            (0, vec![]),
            (0, vec![(0, 0), (0, 1)]),
        ];
        for (page, entries) in bad {
            assert!(
                layout
                    .plan(&[Route { page, entries }], 2, true, None)
                    .is_err()
            );
        }
        let routes = [
            Route {
                page: 0,
                entries: vec![(0, 1)],
            },
            Route {
                page: 1,
                entries: vec![(0, 1)],
            },
        ];
        assert!(layout.plan(&routes, 2, true, None).is_err());
        let routes = [
            Route {
                page: 0,
                entries: vec![(0, 1)],
            },
            Route {
                page: 0,
                entries: vec![(0, 2)],
            },
        ];
        assert!(layout.plan(&routes, 2, false, None).is_err());
        let route = Route {
            page: 0,
            entries: vec![(0, 1)],
        };
        assert!(layout.plan(&[route.clone()], 2, true, Some(7)).is_err());
        assert_eq!(
            layout.plan(&[route], 2, true, Some(0)).unwrap()[0].layer_index,
            1
        );
        assert!(Layout::new(&[paged(&[0, 0], Window::Full)], &[4], 1).is_err());
    }

    #[test]
    fn fingerprints_ignore_capacity_but_identify_every_byte_meaning() {
        let base = Layout::new(&[paged(&[0, 1], Window::Full)], &[2], 1).unwrap();
        let same = Layout::new(&[paged(&[0, 1], Window::Full)], &[8], 1).unwrap();
        assert_eq!(base.fingerprint().unwrap(), same.fingerprint().unwrap());
        for specs in [
            vec![paged(&[1, 0], Window::Full)],
            vec![paged(&[0], Window::Full), paged(&[1], Window::Full)],
            vec![paged(&[0, 1], Window::Sliding(3))],
            vec![paged(&[0, 1], Window::Chunked(3))],
            vec![Spec::Recurrent {
                layers: vec![0, 1],
                state_bytes: 8,
            }],
        ] {
            let other = Layout::new(&specs, &vec![2; specs.len()], 1).unwrap();
            assert_eq!(base.bytes(), other.bytes());
            assert_ne!(base.fingerprint().unwrap(), other.fingerprint().unwrap());
        }
    }

    #[test]
    fn polls_one_batch_once_and_closes_each_owner_once() {
        let layout = Layout::new(&[paged(&[0, 1], Window::Full)], &[2], 1).unwrap();
        let copies = layout
            .plan(
                &[Route {
                    page: 0,
                    entries: vec![(0, 1)],
                }],
                1,
                false,
                None,
            )
            .unwrap();
        let mut pending = Pending::default();
        pending.record(&copies, 7usize).unwrap();
        let polls = Cell::new(0);
        assert!(
            pending
                .check(
                    &copies,
                    |id| *id,
                    |_| {
                        polls.set(polls.get() + 1);
                        Ok::<_, ()>(true)
                    }
                )
                .is_ok()
        );
        assert_eq!(polls.get(), 1);
        assert!(matches!(
            pending.check(&copies, |id| *id, |_| Ok::<_, ()>(false)),
            Err(ClaimError::Busy)
        ));
        assert_eq!(pending.close(|id| *id), vec![7]);
        assert!(matches!(
            pending.check(&copies, |id| *id, |_| Ok::<_, ()>(true)),
            Err(ClaimError::Closed)
        ));
        assert_eq!(pending.record(&copies, 8usize), Err(RecordError::Closed));
        assert_eq!(pending.close(|id| *id), Vec::<usize>::new());
    }

    #[test]
    fn geometry_checks_bounds_and_arithmetic() {
        let pages = Pages::new(16, 3).unwrap();
        assert_eq!((pages.bytes(), pages.count(), pages.total()), (16, 3, 48));
        assert_eq!(pages.range(2).unwrap(), 32..48);
        assert!(pages.range(3).is_err());
        assert!(Pages::new(0, 1).is_err());
        assert!(Pages::new(16, usize::MAX).is_err());
        assert_eq!(Pages::for_budget(16, 47).unwrap(), 2);

        let inconsistent = Pages {
            bytes: usize::MAX,
            count: 2,
            total: usize::MAX,
        };
        assert!(inconsistent.range(1).is_err());
    }
}
