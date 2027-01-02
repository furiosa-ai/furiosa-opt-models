//! FP32 feature rows and channel-first images, and the patch grid an image is cut into.

use crate::tensor::{layout::Single, memory::Rows, prelude::*};
use std::marker::PhantomData;

/// Contiguous channel-first f32 image.
pub type Image<Channels, Height, Width> = HbmTensor<f32, m![1], m![Channels, Height, Width]>;

/// One row of conditioning features.
pub type Vector<Width> = Rows<f32, Single, Width>;

/// Number of nonoverlapping patches in a row-major image grid.
#[derive(Clone, Debug)]
pub struct Grid<Height, Width, PatchHeight, PatchWidth>(
    PhantomData<(Height, Width, PatchHeight, PatchWidth)>,
);

impl<Height: AxisName, Width: AxisName, PatchHeight: AxisName, PatchWidth: AxisName> AxisName
    for Grid<Height, Width, PatchHeight, PatchWidth>
{
    const NAME: Ident = Ident::new("Patches");

    const SIZE: usize = {
        assert!(PatchHeight::SIZE > 0 && PatchWidth::SIZE > 0);
        assert!(Height::SIZE % PatchHeight::SIZE == 0 && Width::SIZE % PatchWidth::SIZE == 0);
        (Height::SIZE / PatchHeight::SIZE) * (Width::SIZE / PatchWidth::SIZE)
    };
}
