//! The text encoder's weights that its chips split; its other leaves are shared modules.

use std::marker::PhantomData;

use furiosa_opt_kernels::models::diffusion::minimax_h3::text_encoder::Sharded;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::codec::TensorView;
use crate::checkpoint::load::Target;
use crate::checkpoint::{Load, Loader, Reader};

impl<In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M + 'static, X: Memory> Load
    for Sharded<In, Out, WI, WO, C, X>
where
    X::Tensor<bf16, C, m![Out, In]>: Target<Reader<HostTensor<bf16, m![{ C }, { m![Out, In] }]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        const {
            assert!(C::SIZE > 0 && In::SIZE > 0 && Out::SIZE > 0);
            assert!(
                (WI::SIZE == In::SIZE && WO::SIZE == Out::SIZE * C::SIZE)
                    || (WO::SIZE == Out::SIZE && WI::SIZE == In::SIZE * C::SIZE)
            );
        }
        loader.strict(|l| {
            let tensor =
                l.leaf::<Reader<HostTensor<bf16, m![{ C }, { m![Out, In] }]>>, _>(|l| {
                    let name = l.name();
                    let layout = if const { WI::SIZE == In::SIZE } {
                        type ByOutput<WO, Out, WI> =
                            m![WO / ({ Symbol<Out> }), WO % ({ Symbol<Out> }), WI];
                        ByOutput::<WO, Out, WI>::to_value()
                    } else {
                        type ByInput<WI, In, WO> =
                            m![WI / ({ Symbol<In> }), WO, WI % ({ Symbol<In> })];
                        ByInput::<WI, In, WO>::to_value()
                    };
                    let image = l.image::<bf16>(<m![WO, WI]>::to_value(), layout)?;
                    Ok(Reader::new(move || TensorView::typed(image.read()?, &name)))
                })?;
            Ok(Self {
                tensor,
                shape: PhantomData,
            })
        })
    }
}
