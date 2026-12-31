use crate::Module;
pub use crate::functional::attention::full::Joint;
use crate::functional::linear::linear;
use crate::modules::linear::Linear;
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Rows projected once into query, key and value columns, each returned as rows; a load orders the
/// head-major `weight` by part, pairing query and key features by `Rotated`, each chip its heads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Projection<L, Head, Rotated = Head>(pub L, pub PhantomData<fn() -> (Head, Rotated)>);

impl<L, Head, Rotated> Projection<L, Head, Rotated> {
    pub const fn new(projection: L) -> Self {
        Self(projection, PhantomData)
    }
}

impl<'x, In: AxisName, W: AxisName, R: AxisName, Chips: M, T, Head, Rotated>
    Module<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for Projection<Linear<In, Joint<W>, Chips, T>, Head, Rotated>
where
    T: Borrow<HbmTensor<bf16, Chips, m![{ Symbol<Joint<W>> }, In]>>,
{
    type Output = (
        HbmTensor<bf16, Chips, m![R, W]>,
        HbmTensor<bf16, Chips, m![R, W]>,
        HbmTensor<bf16, Chips, m![R, W]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> Self::Output {
        let mut parts = [HbmTensor::new(), HbmTensor::new(), HbmTensor::new()];
        linear(device, (input, self.0.tensor(), &(), &mut parts));
        let [query, key, value] = parts;
        (query, key, value)
    }
}
