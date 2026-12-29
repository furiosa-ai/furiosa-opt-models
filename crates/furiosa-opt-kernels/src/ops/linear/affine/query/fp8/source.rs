use super::{HeadScales, Stored, ValueScale, Weight, Weights};
use crate::Module;
use crate::ops::Begin;
use crate::ops::linear::Affine;
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::quantization::Cancelled;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub(crate) struct Panel<'a, Hidden: AxisName, Heads: AxisName, Head: AxisName>(
    pub(crate) &'a Stored<Hidden, Heads, Head>,
);

impl<Hidden: AxisName, Heads: AxisName, Head: AxisName> Module<&mut Weight<Hidden, Heads, Head>>
    for Panel<'_, Hidden, Heads, Head>
{
    type Output = ();

    fn forward(&self, device: &mut Device, slot: &mut Weight<Hidden, Heads, Head>) {
        self.0.view().to_dm_view(&mut device.tdma, slot.view_mut());
    }
}

pub(crate) struct Scales<'a, Hidden: AxisName, Heads: AxisName, Head: AxisName, D: Scalar = f32> {
    pub(crate) stored: &'a HbmTensor<D, Chip, m![Heads, Head]>,
    pub(crate) hidden: PhantomData<Hidden>,
}

impl<Hidden: AxisName, Heads: AxisName, Head: AxisName, D: MaterializableScalar>
    Module<&mut ValueScale<Hidden, Heads, Head, D>> for Scales<'_, Hidden, Heads, Head, D>
{
    type Output = ();

    fn forward(&self, device: &mut Device, slot: &mut ValueScale<Hidden, Heads, Head, D>) {
        self.stored
            .view()
            .to_dm_view(&mut device.tdma, slot.view_mut());
    }
}

/// One half of the query weight's head dimension, written into its half of the resident weight.
pub(crate) struct Half<'a, Hidden: AxisName, Heads: AxisName, Head: AxisName, const HALF: usize>(
    pub(crate) &'a Stored<Hidden, Heads, Head>,
);

impl<Hidden: AxisName, Heads: AxisName, Head: AxisName, const HALF: usize>
    Module<&mut Weight<Hidden, Heads, Head>> for Half<'_, Hidden, Heads, Head, HALF>
{
    type Output = ();

    fn forward(&self, device: &mut Device, weight: &mut Weight<Hidden, Heads, Head>) {
        const { assert!(Head::SIZE == 128 && HALF < 2) };
        self.0
            .view()
            .tile::<m![Head / 64], 1, m![
                Heads / (Heads / 2), Heads % (Heads / 2) / (Heads / 4),
                Heads % (Heads / 4) / (Heads / 8), Hidden / 64, Head / 64 = 1 # 2,
                Heads % (Heads / 8), Head % 64, Hidden % 64
            ]>(HALF)
            .to_dm_view(
                &mut device.tdma,
                weight.view_mut().tile::<m![Head / 64], 1, m![
                    Head / 64 = 1 #{!} 2, Heads % (Heads / 8), Head % 64, Hidden % 64
                ]>(HALF),
            );
    }
}

/// The query projection begun: the first half of its weight's head dimension written to DM.
impl<Hidden: AxisName, Heads: AxisName, Head: AxisName, All: AxisName>
    Module<(Begin<Begin<()>>, Live<(), All>)>
    for Affine<Weights<Hidden, Heads, Head, Cancelled>, ()>
{
    type Output = Begin<Weight<Hidden, Heads, Head>>;

    fn forward(&self, device: &mut Device, _: (Begin<Begin<()>>, Live<(), All>)) -> Self::Output {
        let mut weight = DmTensor::new();
        Half::<_, _, _, 0>(&self.weight.codes).forward(device, &mut weight);
        Begin(weight)
    }
}

/// The begun query projection's second half written.
impl<Hidden: AxisName, Heads: AxisName, Head: AxisName, All: AxisName>
    Module<(Begin<Weight<Hidden, Heads, Head>>, Live<(), All>)>
    for Affine<Weights<Hidden, Heads, Head, Cancelled>, ()>
{
    type Output = Affine<Weight<Hidden, Heads, Head>, ()>;

    fn forward(
        &self,
        device: &mut Device,
        (Begin(mut weight), _): (Begin<Weight<Hidden, Heads, Head>>, Live<(), All>),
    ) -> Self::Output {
        Half::<_, _, _, 1>(&self.weight.codes).forward(device, &mut weight);
        Affine::new(weight, ())
    }
}

/// The key projection written to DM. It lands as a pair, which copies each run of heads over the
/// slices, where a query projection spreads it.
impl<Hidden: AxisName, Heads: AxisName, Head: AxisName, All: AxisName>
    Module<(Begin<()>, Live<(), All>)> for Affine<Weights<Hidden, Heads, Head, Cancelled>, ()>
{
    type Output = Affine<(Weight<Hidden, Heads, Head>, ()), ()>;

    fn forward(&self, device: &mut Device, _: (Begin<()>, Live<(), All>)) -> Self::Output {
        let mut weight = DmTensor::new();
        Panel(&self.weight.codes).forward(device, &mut weight);
        Affine::new((weight, ()), ())
    }
}

/// The value projection written to DM with its head scales.
impl<Hidden: AxisName, Heads: AxisName, Head: AxisName, All: AxisName>
    Module<(Begin<()>, Live<(), All>)>
    for Affine<Weights<Hidden, Heads, Head, HeadScales<Heads, Head>>, ()>
{
    type Output = Affine<(Weight<Hidden, Heads, Head>, ValueScale<Hidden, Heads, Head>), ()>;

    fn forward(&self, device: &mut Device, _: (Begin<()>, Live<(), All>)) -> Self::Output {
        let (stored, scales) = (&self.weight.codes, &self.weight.scales);
        let (mut weight, mut scale) = (DmTensor::new(), DmTensor::new());
        Panel(stored).forward(&mut *device, &mut weight);
        Scales {
            stored: scales,
            hidden: PhantomData,
        }
        .forward(device, &mut scale);
        Affine::new((weight, scale), ())
    }
}
