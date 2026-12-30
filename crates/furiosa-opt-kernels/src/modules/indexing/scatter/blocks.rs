//! Key and value rows written into the slots of a cache cut into blocks.

use super::Scatter;
use crate::Module;
use crate::functional::attention;
use crate::functional::embedding::scatter;
use crate::functional::embedding::scatter::Slots;
use crate::primitives::hardware::layout::Single;
use crate::primitives::{Transport, contramap};
use crate::tensor::cache::{Block, Blocks, KeyValue};
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

impl<
    R: M,
    Heads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Spread: M,
>
    Module<(
        &mut Blocks<Heads, Head, Block, D, Chips>,
        &HbmTensor<i32, Chips, R>,
        &DmTensor<D, Chips, Cluster, m![Heads, { Spread }], m![{ R }, KeyValue, Head]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slot, token): (
            &mut Blocks<Heads, Head, Block, D, Chips>,
            &HbmTensor<i32, Chips, R>,
            &DmTensor<D, Chips, Cluster, m![Heads, { Spread }], m![{ R }, KeyValue, Head]>,
        ),
    ) {
        scatter::scatter_pairs(device, layer, slot, token)
    }
}

impl<Heads: AxisName, Head: AxisName, D: MaterializableScalar, Chips: M>
    Module<(
        &mut Blocks<Heads, Head, Block, D, Chips>,
        &HbmTensor<i32, Chips, m![1]>,
        (
            &HbmTensor<D, Chips, m![Heads, Head]>,
            &HbmTensor<D, Chips, m![Heads, Head]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slot, (key, value)): (
            &mut Blocks<Heads, Head, Block, D, Chips>,
            &HbmTensor<i32, Chips, m![1]>,
            (
                &HbmTensor<D, Chips, m![Heads, Head]>,
                &HbmTensor<D, Chips, m![Heads, Head]>,
            ),
        ),
    ) {
        type Slices<Heads> = m![Heads, 1 # (256 / Heads)];
        let mut token: DmTensor<D, Chips, m![1 # 2], Slices<Heads>, m![1, KeyValue, Head]> =
            DmTensor::new();
        let key = contramap::<
            DmTensor<D, Chips, m![1 # 2], Slices<Heads>, m![Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, key);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                key.view(),
                token
                    .view_mut()
                    .tile::<m![KeyValue], 1, m![1, KeyValue = 1 #{!} 2, Head]>(0),
            ),
        );
        let value = contramap::<
            DmTensor<D, Chips, m![1 # 2], Slices<Heads>, m![Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, value);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                value.view(),
                token
                    .view_mut()
                    .tile::<m![KeyValue], 1, m![1, KeyValue = 1 #{!} 2, Head]>(1),
            ),
        );
        self.forward(device, (layer, slot, &token))
    }
}

impl<
    R: AxisName,
    Heads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Spread: M,
>
    Module<(
        &mut Blocks<Heads, Head, Block, D, Chips>,
        Slots<'_, R, Chips>,
        &DmTensor<D, Chips, Cluster, m![Heads, { Spread }], m![R, KeyValue, Head]>,
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slots, token): (
            &mut Blocks<Heads, Head, Block, D, Chips>,
            Slots<'_, R, Chips>,
            &DmTensor<D, Chips, Cluster, m![Heads, { Spread }], m![R, KeyValue, Head]>,
        ),
    ) {
        scatter::scatter_live_pairs(device, layer, slots, token)
    }
}

/// Rows spread over the lanes of each head's slices, as the dense projection leaves them: each
/// row's key and value move beside each other into the row's token, then only the live rows write.
impl<R: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Module<(
        &mut Blocks<Heads, Head, Block, bf16, Chips>,
        Slots<'_, R, Chips>,
        (
            &attention::Heads<R, Heads, Single, Head>,
            &attention::Heads<R, Heads, Single, Head>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slots, (key, value)): (
            &mut Blocks<Heads, Head, Block, bf16, Chips>,
            Slots<'_, R, Chips>,
            (
                &attention::Heads<R, Heads, Single, Head>,
                &attention::Heads<R, Heads, Single, Head>,
            ),
        ),
    ) {
        let mut token: DmTensor<
            bf16,
            Chips,
            m![1 # 2],
            m![Heads, 1 # (256 / Heads)],
            m![R, KeyValue, Head],
        > = DmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                key.view(),
                token
                    .view_mut()
                    .tile::<m![KeyValue], 1, m![R, KeyValue = 1 #{!} 2, Head]>(0),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                value.view(),
                token
                    .view_mut()
                    .tile::<m![KeyValue], 1, m![R, KeyValue = 1 #{!} 2, Head]>(1),
            ),
        );
        self.forward(device, (layer, slots, &token))
    }
}

/// A launch's keys and values as attention projects them: only the live rows write, each into the
/// slot the write operand names for it, in the layer's blocks.
impl<R: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Module<(
        &mut Blocks<Heads, Head, Block, bf16, Chips>,
        &HbmTensor<i32, Chips, m![R]>,
        (
            &Live<attention::Heads<R, Heads, Single, Head>, R>,
            &Live<attention::Heads<R, Heads, Single, Head>, R>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slot, (key, value)): (
            &mut Blocks<Heads, Head, Block, bf16, Chips>,
            &HbmTensor<i32, Chips, m![R]>,
            (
                &Live<attention::Heads<R, Heads, Single, Head>, R>,
                &Live<attention::Heads<R, Heads, Single, Head>, R>,
            ),
        ),
    ) {
        self.forward(
            device,
            (layer, (slot, key.with(())), (key.value(), value.value())),
        )
    }
}

impl<R: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Module<(
        &mut Blocks<Heads, Head, Block, bf16, Chips>,
        &HbmTensor<i32, Chips, m![R]>,
        usize,
        (
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slots, count, rows): (
            &mut Blocks<Heads, Head, Block, bf16, Chips>,
            &HbmTensor<i32, Chips, m![R]>,
            usize,
            (
                &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
                &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            ),
        ),
    ) {
        scatter::scatter_tile(device, layer, slots, count, rows)
    }
}

impl<R: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Module<(
        &mut Blocks<Heads, Head, Block, bf16, Chips>,
        &HbmTensor<i32, Chips, m![R]>,
        &HbmTensor<i32, Chips, m![1]>,
        (
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (layer, slots, prefix, (keys, values)): (
            &mut Blocks<Heads, Head, Block, bf16, Chips>,
            &HbmTensor<i32, Chips, m![R]>,
            &HbmTensor<i32, Chips, m![1]>,
            (
                &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
                &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            ),
        ),
    ) {
        let raw = contramap::<i32, { Transport::Tdma }, (), _>(device, prefix.view());
        let count = if raw > 0 { raw as usize } else { 0 };
        self.forward(device, (layer, slots, count, (keys, values)));
    }
}
