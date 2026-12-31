//! [`Load`] of the learned rows a stream keeps among its tokens.

use crate::Error;
use crate::checkpoint::load::Target;
use crate::checkpoint::{Load, Loader, Reader};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::registers::{
    RegisterShape, Registers,
};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

impl<
    W: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M + 'static,
    T: Target<Reader<Vec<f32>>>,
    const SHAPE: RegisterShape,
> Load for Registers<W, AT, N, Chips, T, SHAPE>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let rows = l.field("rows", "", |l| {
                l.leaf(|l| {
                    const {
                        if let RegisterShape::Batched(learned) = SHAPE {
                            assert!(learned <= N);
                        }
                    }
                    l.reader(
        |dtype, shape| {
            match SHAPE {
                RegisterShape::Flattened => {
                    let rows: usize = shape
                        .split_last()
                        .map_or(0, |(_, rows)| rows.iter().product());
                    if shape.last() != Some(&W::SIZE) || rows > N {
                        return Err(format!(
                            "shape {shape:?}, the leaf holds at most {N} rows of {}",
                            W::SIZE
                        ));
                    }
                }
                RegisterShape::Batched(learned) => {
                    Loader::same_shape(shape, &[1, learned, W::SIZE])?;
                }
            }
            Loader::float(dtype)
        },
        |view| {
            let mut values = view.floats().expect("a float dtype was admitted");
            values.resize(N * W::SIZE, 0.0);
            Ok(values.repeat(Chips::SIZE))
        },
    )
                })
            })?;
            Ok(Self {
                rows,
                shape: PhantomData,
            })
        })
    }
}
