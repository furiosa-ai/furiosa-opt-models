use super::*;
use crate::Module;

/// Seeds a group's state from its own fresh keys under the block's causal mask. The guest runs
/// behind the block's key and mask loads, where the group's queue idles through its softmax.
pub(super) fn causal_block<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    T: Group<KvHeads, Groups, Head>,
    All: AxisName,
    W: AxisName,
    H,
    S,
>(
    context: &mut Device,
    input: &Input<'_, KvHeads, Groups, Head, All, W>,
    (key, source): (
        fresh::Keys<KvHeads, Groups, Head>,
        &mut Load<'_, '_, KvHeads, Groups, Head, All, W, T::Fresh>,
    ),
    queries: &impl QueryTiles<KvHeads, Groups, Head>,
    state: (
        &mut impl state::Tiles<KvHeads, Groups, Head>,
        &mut impl state::Tiles<KvHeads, Groups, Head>,
    ),
    (guest, (boundary, place), keeps): (impl Fn() -> usize, (&H, &mut S), usize),
) where
    H: for<'s> Module<&'s mut S, Output = ()>,
{
    let scores = T::scores(input.attention, context, (&mut *source, key), queries);
    // Behind the key loads, so it arrives during the contractions.
    let mask = T::mask::<All, W>(context, input);
    for _ in 0..keeps {
        for _ in 0..guest() {
            boundary.forward(&mut *context, &mut *place);
        }
    }
    T::seed(context, (&scores, &mask), source, state);
}
