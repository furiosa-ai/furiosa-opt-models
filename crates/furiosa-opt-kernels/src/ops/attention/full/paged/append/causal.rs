use super::*;
use crate::Begin;
use crate::Module;

/// Seeds a group's state from its own fresh keys under the block's causal mask.
pub(super) struct CausalBlock<T>(pub(super) PhantomData<T>);

#[must_use]
pub(super) struct Scored<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    T: Group<KvHeads, Groups, Head>,
> {
    scores: history::PanelScores<KvHeads, Groups, T::Fresh, T>,
    mask: GroupMask<KvHeads, Groups, Head, T>,
}
