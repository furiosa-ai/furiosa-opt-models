use super::group::Group;
use super::*;
use crate::Module;
use crate::functional::normalization::span::Spill;
use crate::functional::rotary::group::{OutputHalf, Rotated};
use crate::primitives::{Transport, contramap};

/// A launch's query rows in HBM: `Groups` query heads of `Head` features for each of `KvHeads`.
type QueryRows<All, KvHeads, Groups, Head> = HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>;

/// A launch's key or value rows in HBM: `KvHeads` heads of `Head` features a row.
type HeadRows<All, KvHeads, Head> = HbmTensor<bf16, Chip, m![All, KvHeads, Head]>;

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
        // SAFETY: BF16 names the same reduced slices as the contraction.
        let rows = unsafe {
            rows.view().reshape::<
            Chip,
            Cluster<Heads>,
            Reduced<G, Heads, QuerySpread<G, Heads>>,
            m![{ QueryLocal<G, Heads> }, Tile % 8, OutputHalf, Half],
        >()
        };
        contramap::<_, { Transport::Tdma }, (), _>(context, (rows, G::window(query, start)));
    }
}

/// The values, then the rotated keys, of a group's tiles from row `start`.
impl<G: Group, Half: AxisName, All: AxisName, KvHeads: AxisName, Head: AxisName>
    Module<(
        &mut (HeadRows<All, KvHeads, Head>, HeadRows<All, KvHeads, Head>),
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
            &mut (HeadRows<All, KvHeads, Head>, HeadRows<All, KvHeads, Head>),
            (
                &Rotated<Cluster<KvHeads>, PairSlices<G, KvHeads>, PairLocal<KvHeads>, Half>,
                &Pairs<G, KvHeads, Head>,
            ),
            usize,
        ),
    ) {
        // SAFETY: BF16 names the same reduced slices as the contraction.
        let values = unsafe {
            values.view().reshape::<
            Chip,
            Cluster<KvHeads>,
            Reduced<G, KvHeads, G::Copies>,
            m![KvHeads % (KvHeads / 8), Tile % 8, Head],
        >()
        };
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (values, G::window(value.view_mut(), start)),
        );
        // SAFETY: Head concatenates the output half and feature coordinates in HBM order.
        let key = unsafe {
            key.view_mut()
                .reshape::<Chip, m![All, KvHeads, OutputHalf, Half]>()
        };
        // SAFETY: BF16 names the same reduced slices as the contraction.
        let keys = unsafe {
            keys.view().reshape::<
            Chip,
            Cluster<KvHeads>,
            Reduced<G, KvHeads, G::Copies>,
            m![KvHeads % (KvHeads / 8), Tile % 8, OutputHalf, Half],
        >()
        };
        contramap::<_, { Transport::Tdma }, (), _>(context, (keys, G::window(key, start)));
    }
}
