//! [`Fill`]: one value in every place of a tensor, or of a part of one.

use core::mem;

use furiosa_opt_std::prelude::*;

use super::Contramap;
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;

/// A value that stands where a source does: every place takes the scalar whose bits are `BITS`, as
/// `Fill::<{ 1.5_f32.to_bits() }>`, and `Fill::<0>` is zero in every scalar.
///
/// A fill's value is a part of its command, so it is a part of the type.
#[derive(Clone, Copy, Debug)]
pub struct Fill<const BITS: u32>;

impl<const BITS: u32> Fill<BITS> {
    const fn value<D: MaterializableScalar>() -> D {
        assert!(
            size_of::<D>() * 8 == D::BITS && (D::BITS == 32 || BITS >> D::BITS == 0),
            "a fill has the bits of one scalar of whole bytes"
        );
        // SAFETY: a scalar is a number of as many bits as are read, any of which are a value of it.
        unsafe {
            match D::BITS {
                8 => mem::transmute_copy(&(BITS as u8)),
                16 => mem::transmute_copy(&(BITS as u16)),
                32 => mem::transmute_copy(&BITS),
                _ => panic!("a fill has 8, 16 or 32 bits"),
            }
        }
    }
}

impl<const BITS: u32, D: MaterializableScalar, X: M, C: M, S: M, E: M> Command<Fill<BITS>>
    for Contramap<DmTensor<D, X, C, S, E>, { Transport::Direct(Tu::Sub) }>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn execute(self, device: &mut Device, value: Fill<BITS>) -> Self::Output {
        let mut filled = DmTensor::new();
        self.execute(device, (value, filled.view_mut()));
        filled
    }
}

impl<'a, const BITS: u32, D: MaterializableScalar, X: M, C: M, S: M, E: M>
    Command<(Fill<BITS>, DmTensorViewMut<'a, D, X, C, S, E>)>
    for Contramap<DmTensor<D, X, C, S, E>, { Transport::Direct(Tu::Sub) }>
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (_, mut into): (Fill<BITS>, DmTensorViewMut<'a, D, X, C, S, E>),
    ) {
        into.memset(const { Fill::<BITS>::value::<D>() }, &mut device.sub);
    }
}
