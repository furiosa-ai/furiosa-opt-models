use super::*;
use crate::ops::linear::query::group::PairOrTile;
use crate::ops::normalization::span::Spill;
use crate::ops::rotary::group::{OutputHalf, Rotated};

/// A launch's query rows in HBM: `Groups` query heads of `Head` features for each of `KvHeads`.
type QueryRows<All, KvHeads, Groups, Head> = HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>;

/// A launch's key or value rows in HBM: `KvHeads` heads of `Head` features a row.
type HeadRows<All, KvHeads, Head> = HbmTensor<bf16, Chip, m![All, KvHeads, Head]>;

/// A launch's key rows, then its value rows, in HBM.
type Retained<All, KvHeads, Head> = (HeadRows<All, KvHeads, Head>, HeadRows<All, KvHeads, Head>);

/// The rotated queries of a group's tiles from row `start`.
impl<
    G: Group,
    Heads: AxisName,
    Half: AxisName,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>
    Module<(
        &mut QueryRows<All, KvHeads, Groups, Head>,
        &Rotated<Cluster<Heads>, QuerySlices<G, Heads>, QueryLocal<G, Heads>, Half>,
        usize,
    )> for Spill
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (place, rows, start): (
            &mut QueryRows<All, KvHeads, Groups, Head>,
            &Rotated<Cluster<Heads>, QuerySlices<G, Heads>, QueryLocal<G, Heads>, Half>,
            usize,
        ),
    ) {
        const { assert!(KvHeads::SIZE * Groups::SIZE == Heads::SIZE) };
        // SAFETY: the KV heads' query groups are the query heads, the head the output half and
        // feature coordinates, in HBM order.
        let query = unsafe {
            place
                .view_mut()
                .reshape::<Chip, m![All, Heads, OutputHalf, Half]>()
        };
        // SAFETY: BF16 names the same reduced slices as the FP8 contraction.
        let rows = unsafe {
            rows.view().reshape::<Chip, Cluster<Heads>, Reduced<G, Heads, QuerySpread<G, Heads>>,
                m![{ QueryLocal<G, Heads> }, Tile % 8, OutputHalf, Half]>()
        };
        rows.to_hbm_view(&mut context.tdma, G::window(query, start));
    }
}

/// The rotated queries of a period of a pair of tiles or of a single tile.
impl<'p, 'r, P, S, All: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &'p mut QueryRows<All, KvHeads, Groups, Head>,
        &'r PairOrTile<P, S>,
        usize,
    )> for Spill
where
    Self: Module<(&'p mut QueryRows<All, KvHeads, Groups, Head>, &'r P, usize), Output = ()>
        + Module<(&'p mut QueryRows<All, KvHeads, Groups, Head>, &'r S, usize), Output = ()>,
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (place, rows, start): (
            &'p mut QueryRows<All, KvHeads, Groups, Head>,
            &'r PairOrTile<P, S>,
            usize,
        ),
    ) {
        match rows {
            PairOrTile::Pair(rows) => self.forward(context, (place, rows, start)),
            PairOrTile::Tile(rows) => self.forward(context, (place, rows, start)),
        }
    }
}

/// The values, then the rotated keys, of a group's tiles from row `start`.
impl<G: Group, Half: AxisName, All: AxisName, KvHeads: AxisName, Head: AxisName>
    Module<(
        &mut Retained<All, KvHeads, Head>,
        (
            &Rotated<Cluster<KvHeads>, PairSlices<G, KvHeads>, PairLocal<KvHeads>, Half>,
            &Pairs<G, KvHeads, Head>,
        ),
        usize,
    )> for Spill
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        ((key, value), (keys, values), start): (
            &mut Retained<All, KvHeads, Head>,
            (
                &Rotated<Cluster<KvHeads>, PairSlices<G, KvHeads>, PairLocal<KvHeads>, Half>,
                &Pairs<G, KvHeads, Head>,
            ),
            usize,
        ),
    ) {
        // SAFETY: BF16 names the same reduced slices as the FP8 contraction.
        let values = unsafe {
            values.view().reshape::<Chip, Cluster<KvHeads>, Reduced<G, KvHeads, G::Copies>,
                m![KvHeads % (KvHeads / 8), Tile % 8, Head]>()
        };
        values.to_hbm_view(&mut context.tdma, G::window(value.view_mut(), start));
        // SAFETY: Head concatenates the output half and feature coordinates in HBM order.
        let key = unsafe {
            key.view_mut()
                .reshape::<Chip, m![All, KvHeads, OutputHalf, Half]>()
        };
        // SAFETY: BF16 names the same reduced slices as the FP8 contraction.
        let keys = unsafe {
            keys.view().reshape::<Chip, Cluster<KvHeads>, Reduced<G, KvHeads, G::Copies>,
                m![KvHeads % (KvHeads / 8), Tile % 8, OutputHalf, Half]>()
        };
        keys.to_hbm_view(&mut context.tdma, G::window(key, start));
    }
}

/// The values and rotated keys of a period of a pair of tiles or of a single tile; a period's
/// keys and values share its geometry, so no other pairing occurs.
impl<'p, 'r, KP, KS, VP, VS, All: AxisName, KvHeads: AxisName, Head: AxisName>
    Module<(
        &'p mut Retained<All, KvHeads, Head>,
        (&'r PairOrTile<KP, KS>, &'r PairOrTile<VP, VS>),
        usize,
    )> for Spill
where
    Self: Module<
            (
                &'p mut Retained<All, KvHeads, Head>,
                (&'r KP, &'r VP),
                usize,
            ),
            Output = (),
        > + Module<
            (
                &'p mut Retained<All, KvHeads, Head>,
                (&'r KS, &'r VS),
                usize,
            ),
            Output = (),
        >,
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (place, rows, start): (
            &'p mut Retained<All, KvHeads, Head>,
            (&'r PairOrTile<KP, KS>, &'r PairOrTile<VP, VS>),
            usize,
        ),
    ) {
        match rows {
            (PairOrTile::Pair(keys), PairOrTile::Pair(values)) => {
                self.forward(context, (place, (keys, values), start))
            }
            (PairOrTile::Tile(keys), PairOrTile::Tile(values)) => {
                self.forward(context, (place, (keys, values), start))
            }
            _ => {}
        }
    }
}
