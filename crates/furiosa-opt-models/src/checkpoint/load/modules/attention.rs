//! [`Load`] implementation for the coefficients of a joint query, key and value projection.

use furiosa_opt_kernels::modules::linear::{Joint, JointWeight};
use furiosa_opt_kernels::modules::rotary::Rotary;
use furiosa_opt_kernels::tensor::Weight;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;

use crate::Error;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Load, Loader, Reader, TensorView};

/// Projects every row on each chip, so each takes all heads.
impl<
    In: AxisName,
    W: AxisName,
    Chips: M + 'static,
    Element: M + 'static,
    Head: AxisName,
    Rotated: AxisName,
> Load for JointWeight<Weight<In, Joint<W>, Chips, Source<bf16, Chips, Element>>, Head, Rotated>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.beside("qkv_proj.weight", |l| {
                l.leaf(
                    |l| {
                        const {
                            assert!(
                                W::SIZE > 0 && In::SIZE > 0 && W::SIZE.is_multiple_of(Head::SIZE)
                            )
                        };
                        let rows = Joint::<W>::SIZE;
                        let (name, dtype) = l.expect_shape(&[rows, In::SIZE])?;
                        TensorView::admit_bf16(dtype, &name)?;
                        let stored = l.stored(&name);
                        Ok(Reader::new(move || {
                            let view = stored.view();
                            let data = view.bf16(&name)?;
                            let src: &[u8] = &data;
                            let (count, row) = (W::SIZE / Head::SIZE, In::SIZE * size_of::<bf16>());
                            let mut joint = vec![0_u8; rows * row];
                            for head in 0..count {
                                for part in 0..3 {
                                    for dim in 0..Head::SIZE {
                                        let to = match part {
                                            2 => dim,
                                            _ => Rotary::<Head, Rotated>::paired(dim),
                                        };
                                        let from = ((head * 3 + part) * Head::SIZE + dim) * row;
                                        let at = ((part * count + head) * Head::SIZE + to) * row;
                                        joint[at..][..row].copy_from_slice(&src[from..][..row]);
                                    }
                                }
                            }
                            let joint = joint.repeat(Chips::SIZE);
                            TensorView::typed::<
                                bf16,
                                m![{ Chips }, { m![{ Symbol<Joint<W>> }, In] }],
                            >(HostBuffer::from_vec(joint), &name)
                        }))
                    },
                )
            })
            .map(|joint| Self::new(Weight::new(joint)))
        })
    }
}
