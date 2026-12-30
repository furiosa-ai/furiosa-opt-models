//! [`Load`] of the learned rows an image encoder adds to its patches.

use crate::Error;
use crate::checkpoint::load::{RawReader, Target};
use crate::checkpoint::{Load, Loader};
use furiosa_opt_kernels::kernels::embedding::scatter::RegisterShape;
use furiosa_opt_kernels::modules::vision::Registers;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

fn learned_registers<
    W: AxisName,
    const N: usize,
    Chips: M + 'static,
    const SHAPE: RegisterShape,
>(
    loader: &mut Loader<'_>,
) -> Result<RawReader<f32>, Error> {
    const {
        if let RegisterShape::Batched(learned) = SHAPE {
            assert!(learned <= N);
        }
    }
    loader.reader(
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
}

impl<
    W: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M + 'static,
    T: Target<RawReader<f32>>,
    const SHAPE: RegisterShape,
> Load for Registers<W, AT, N, Chips, T, SHAPE>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let rows = l.field("rows", "", |l| {
                l.leaf(learned_registers::<W, N, Chips, SHAPE>)
            })?;
            Ok(Self {
                rows,
                shape: PhantomData,
            })
        })
    }
}
