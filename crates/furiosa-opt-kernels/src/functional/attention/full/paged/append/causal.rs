use super::*;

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
>(
    context: &mut Device,
    input: &Input<'_, KvHeads, Groups, Head, All, W>,
    (key, source): (
        fresh::Keys<KvHeads, Groups, Head>,
        &mut Load<'_, '_, KvHeads, Groups, Head, All, W, T::Fresh>,
    ),
    queries: &history::Group<KvHeads, Groups, Head, T>,
    state: (
        &mut impl state::Tiles<KvHeads, Groups, Head>,
        &mut impl state::Tiles<KvHeads, Groups, Head>,
    ),
    (guest, boundary, keeps): (impl Fn() -> usize, &mut H, usize),
) where
    H: FnMut(&mut Device),
{
    let scores = T::scores(input.attention, context, (&mut *source, key), queries);
    // Behind the key loads, so it arrives during the contractions.
    let mask = T::mask::<All, W>(context, input);
    for _ in 0..keeps {
        for _ in 0..guest() {
            boundary(&mut *context);
        }
    }
    T::seed(context, (&scores, &mask), source, state);
}
