//! Decoder cache spec and storage, separated by model geometry and allocation lifecycle.
//!
//! - [`spec`] defines pools, cache groups, layer ownership, and byte validation.
//! - [`storage`] allocates HBM pages and lends typed layer views for one call at a time.

mod layer_set;
mod spec;
mod storage;

pub use layer_set::LayerSet;
pub use spec::{CacheSpec, FullHistoryPagedCache, Group, Kind, Pool};
#[cfg(test)]
use storage::Views;
pub use storage::{Cache, CacheView};

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::HbmBuffer;
    use std::{io, ops::Range, sync::Mutex};

    /// One pool of `bytes`-byte pages, one paged group over `layers`.
    fn paged(bytes: usize, layers: Range<usize>) -> CacheSpec {
        CacheSpec {
            pools: vec![Pool { block: 16, bytes }],
            groups: vec![Group {
                pool: 0,
                layers: LayerSet::contiguous(layers),
                kind: Kind::Paged { window: None },
            }],
        }
    }

    /// A cache of no storage, for loans whose views read none.
    fn detached() -> Cache {
        Cache {
            layers: Vec::new(),
            blocks: 1,
            spec: paged(64, 0..0),
            views: Mutex::new(Views::Empty),
        }
    }

    /// Every layer of every group holds a page of its pool for each block, group by group.
    #[test]
    fn sizes_each_layer_a_page_a_block() -> io::Result<()> {
        let mut spec = paged(64, 0..2);
        spec.pools.push(Pool {
            block: 16,
            bytes: 32,
        });
        spec.groups.push(Group {
            pool: 1,
            layers: LayerSet::contiguous(2..3),
            kind: Kind::State,
        });
        let device = furiosa_opt_models::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::new(&device, &spec, 3)?;
        let layers = cache.layers();
        assert_eq!(
            layers.iter().map(HbmBuffer::size).collect::<Vec<_>>(),
            [192, 192, 96]
        );
        assert_eq!(layers[0].addr() + layers[0].size(), layers[1].addr());
        Ok(())
    }

    /// Each rule refuses a cache that breaks only it, as invalid input with its own message.
    #[test]
    fn refuses_unallocatable_caches() {
        let mut orphan = paged(64, 0..1);
        orphan.groups[0].pool = 1;
        let mut tokenless = paged(64, 0..1);
        tokenless.pools[0].block = 0;
        let cases = [
            (paged(64, 0..1), 0, "cache blocks must be positive"),
            (orphan, 1, "cache group names no pool"),
            (paged(0, 0..1), 1, "cache pool has empty blocks"),
            (tokenless, 1, "cache pool has empty blocks"),
            (
                paged(64, 0..1),
                (1 << 25) + 1,
                "cache blocks pass I32 byte offsets",
            ),
            (
                paged(64, 0..1),
                usize::MAX,
                "cache blocks pass I32 byte offsets",
            ),
        ];
        for (spec, blocks, message) in cases {
            let error = spec.sizes(blocks).expect_err(message);
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{message}");
            assert_eq!(error.to_string(), message);
        }
        assert!(paged(64, 0..1).sizes(1 << 25).is_ok());
    }

    /// A budget covers every group's layers and the draft cache sharing the same ranks.
    #[test]
    fn limits_blocks_by_all_layers_and_shared_caches() -> io::Result<()> {
        let mut target = paged(64, 0..2);
        target.pools.push(Pool {
            block: 16,
            bytes: 32,
        });
        target.groups.push(Group {
            pool: 1,
            layers: LayerSet::contiguous(2..3),
            kind: Kind::State,
        });
        let draft = paged(16, 0..3);
        let budget = 208 * 8 - 1;
        let blocks = target.max_blocks_for_budget(budget, &[&draft])?;
        assert_eq!(blocks, 7);
        let allocated = |blocks| -> io::Result<usize> {
            Ok(target.allocation_bytes(blocks, 1)? + draft.allocation_bytes(blocks, 1)?)
        };
        assert!(allocated(blocks)? <= budget);
        assert!(allocated(blocks + 1)? > budget);
        assert_eq!(target.max_blocks_for_budget(207, &[&draft])?, 0);
        Ok(())
    }

    /// The first loan of a type builds its views and later loans borrow them, one at a time; a
    /// loan of another type builds its own in their place.
    #[test]
    fn lends_its_views_to_one_call_at_a_time() -> io::Result<()> {
        let cache = detached();
        let mut lent = cache.lend(|_| Ok(7u8))?;
        *lent += 1;
        let error = cache
            .lend(|_| Ok(0u8))
            .err()
            .expect("a lent cache is refused");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(error.to_string(), "cache is already borrowed");
        drop(lent);
        let built = |_: &[HbmBuffer]| -> io::Result<u8> { unreachable!("the views exist") };
        assert_eq!(*cache.lend(built)?, 8);
        assert_eq!(*cache.lend(|_| Ok(3u16))?, 3);
        assert_eq!(*cache.lend(|_| Ok(1u8))?, 1);
        Ok(())
    }
}
