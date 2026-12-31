use super::*;

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, All: AxisName, W: AxisName>
    Input<'_, KvHeads, Groups, Head, All, W>
{
    /// Seeds a group's state from its own fresh keys under the block's causal mask. The guest runs
    /// behind the block's key and mask loads, where the group's queue idles through its softmax.
    #[inline(always)]
    pub(super) fn seed<T: Group<KvHeads, Groups, Head>, H>(
        &self,
        context: &mut Device,
        (key, source): (
            fresh::Keys<KvHeads, Groups, Head>,
            &mut Load<'_, '_, KvHeads, Groups, Head, All, W, T::Fresh>,
        ),
        queries: &history::Group<KvHeads, Groups, Head, T>,
        state: (
            &mut state::Carry<KvHeads, Groups, Head, T>,
            &mut state::Running<KvHeads, Groups, T>,
        ),
        (guest, boundary, keeps): (impl Fn() -> usize, &mut H, usize),
    ) where
        H: FnMut(&mut Device),
    {
        let scores = T::scores(self.attention, context, (&mut *source, key), queries);
        // Behind the key loads, so it arrives during the contractions.
        let mask = T::mask::<All, W>(context, self);
        for _ in 0..keeps {
            for _ in 0..guest() {
                boundary(&mut *context);
            }
        }
        T::seed(context, (&scores, &mask), source, state);
    }
}
