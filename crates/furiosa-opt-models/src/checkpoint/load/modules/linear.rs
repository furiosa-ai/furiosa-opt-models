//! [`Load`] implementation for the coefficients of a projection packed in groups.

use std::marker::PhantomData;

use furiosa_opt_kernels::modules::linear::grouped::{self, Grouped};
use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::{Load, Loader, TensorView};
use crate::tensor::host;

impl<In: AxisName, Out: AxisName, Chips: M + 'static> Load
    for Grouped<In, Out, Chips, host::Storage>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            if TensorView::splits::<Chips, m![Out, In]>() {
                return Err(Error::Unsupported {
                    name: l.name(),
                    reason: "grouped checkpoint load cannot split Out or In across chips".into(),
                });
            }
            let weight = l.leaf(|l| l.host::<bf16, m![Out, In], grouped::Layout<In, Out>>())?;
            Ok(Self {
                weight,
                shape: PhantomData,
            })
        })
    }
}
