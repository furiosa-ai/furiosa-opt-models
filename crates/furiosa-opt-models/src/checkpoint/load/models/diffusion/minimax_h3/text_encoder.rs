//! The text encoder's parameters that its chips split; its other leaves are shared modules.

use std::marker::PhantomData;

use furiosa_opt_kernels::models::diffusion::minimax_h3::text_encoder::Sharded;
use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::{Load, Loader, Reader, TensorView};
use crate::tensor::host;

impl<In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M + 'static> Load
    for Sharded<In, Out, WI, WO, C, host::Storage>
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
            let tensor = l.leaf(|l| {
                let name = l.name();
                let layout = if const { WI::SIZE == In::SIZE } {
                    type ByOutput<WO, Out, WI> =
                        m![WO / ({ Symbol<Out> }), WO % ({ Symbol<Out> }), WI];
                    ByOutput::<WO, Out, WI>::to_value()
                } else {
                    type ByInput<WI, In, WO> = m![WI / ({ Symbol<In> }), WO, WI % ({ Symbol<In> })];
                    ByInput::<WI, In, WO>::to_value()
                };
                let image = l.image::<bf16>(<m![WO, WI]>::to_value(), layout)?;
                Ok(Reader::new(move || {
                    let image = image.read()?;
                    TensorView::typed::<bf16, m![{ C }, { m![Out, In] }]>(image, &name)
                }))
            })?;
            Ok(Self {
                tensor,
                shape: PhantomData,
            })
        })
    }
}
