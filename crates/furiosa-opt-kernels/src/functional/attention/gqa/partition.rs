use super::shard::Partition;
use crate::tensor::{prelude::*, scalar::F32};
use core::marker::PhantomData;

pub(crate) struct Shards<
    Chip,
    Cluster,
    Slices,
    Agreed,
    Merged,
    Rows,
    Groups,
    Head,
    Keys,
    Key,
    const SHARDS: usize,
    const SCALE: usize,
>(
    PhantomData<(
        Chip,
        Cluster,
        Slices,
        Agreed,
        Merged,
        Rows,
        Groups,
        Head,
        Keys,
        Key,
    )>,
);

impl<
    Chip: M,
    Cluster: M,
    Slices: Cells,
    Agreed: Cells,
    Merged: M,
    Rows: Cells,
    Groups: Cells,
    Head: M,
    Keys: M,
    Key: AxisName,
    const SHARDS: usize,
    const SCALE: usize,
> Partition
    for Shards<Chip, Cluster, Slices, Agreed, Merged, Rows, Groups, Head, Keys, Key, SHARDS, SCALE>
{
    type Chip = Chip;
    type Cluster = Cluster;
    type Slices = Slices;
    type Agreed = Agreed;
    type Merged = Merged;
    type Rows = Rows;
    type Groups = Groups;
    type Head = Head;
    type Keys = Keys;
    type Key = Key;

    const SHARDS: usize = SHARDS;
    const DIVISOR: f32 = F32::<SCALE>::DIVISOR;
}
