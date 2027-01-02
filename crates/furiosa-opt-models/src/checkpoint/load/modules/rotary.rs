//! [`Load`] implementation for table-free [`Rotary`] modules.

use crate::Error;
use crate::checkpoint::{Load, Loader};
use furiosa_opt_kernels::modules::rotary::Rotary;
use furiosa_opt_std::prelude::*;

impl<Head: AxisName, Rotated: AxisName, D: Scalar, Chips: M> Load
    for Rotary<Head, Rotated, D, Chips, ()>
{
    fn load(_: &mut Loader<'_>) -> Result<Self, Error> {
        Ok(Self::new())
    }
}
