//! FP8 codes and their FP32 scales: a row's largest magnitude, the scale that takes it to the largest
//! finite code, and the codes under it.

use furiosa_opt_std::prelude::*;

use crate::functional::On;
use crate::primitives::order::{Dense, Lanes, Packets};
use crate::primitives::reduce::{Along, Everywhere};
use crate::primitives::{Command, Contramap, Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::layout::{AxisFactor, FetchWidth, same_mapping};
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::scalar::Finite;
use crate::tensor::view;

pub(crate) mod nvfp4;

/// Values, and the scales that a caller holds for them, by how they lie: [`quantize`].
pub trait Quantize<Out> {
    fn execute(self, device: &mut Device) -> Out;
}

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

/// Rows of `K` features, fetched as wide as they lie together.
type Order<Rows, K> = Packets<
    m![{ Rows }, { K } / 8],
    m![{ K } % 8],
    m![{ K } % 8],
    m![{ Rows }, { K } / ({ Symbol<FetchWidth<bf16, K>> })],
    m![{ K } % ({ Symbol<FetchWidth<bf16, K>> })],
>;

/// The least scale of a row, so that a row of zeros divides.
const FLOOR: f32 = 1.0 / (f8e4m3::LARGEST * 512.0);

/// Scales each row by its largest magnitude, that of every slice which `ScaleS` joins, and encodes it.
impl<const T: Tu, X, C, S, ScaleS, Lead, K>
    Quantize<
        Scaled<
            Dm<f8e4m3, X, C, S, Pair<Lead, K>>,
            Dm<f32, X, C, ScaleS, Lead>,
            { Quantization::Fp8Channel },
        >,
    > for On<T, &Dm<bf16, X, C, S, Pair<Lead, K>>>
where
    Device: AsMut<TuContext<T>>,
    X: M + 'static,
    C: M + 'static,
    S: M + 'static,
    ScaleS: M + 'static,
    Lead: M + 'static,
    K: AxisFactor + 'static,
    Contramap<VrfTensor<f32, X, C, S, Lead>, { Transport::Direct(Tu::Sub) }>:
        for<'b> Command<&'b Dm<f32, X, C, ScaleS, Lead>, Output = VrfTensor<f32, X, C, S, Lead>>,
{
    #[inline(always)]
    fn execute(
        self,
        device: &mut Device,
    ) -> Scaled<
        Dm<f8e4m3, X, C, S, Pair<Lead, K>>,
        Dm<f32, X, C, ScaleS, Lead>,
        { Quantization::Fp8Channel },
    > {
        let On(rows) = self;
        const {
            assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
            assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
        }
        let scales: Dm<f32, X, C, ScaleS, Lead> = if const { same_mapping::<S, ScaleS>() } {
            let scales = reduce(
                device,
                Reduce::<
                    { ReduceOp::Max },
                    Dm<f32, X, C, S, Lead>,
                    Along<K::Axis, Order<Lead, K>, Lead, Dense>,
                    T,
                >::on(
                    |x| x.abs().narrow(),
                    |largest| largest.div(f8e4m3::LARGEST).pad().max(FLOOR),
                ),
                rows.view(),
            );
            view::regroup(scales)
        } else {
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Max },
                    Dm<f32, X, C, ScaleS, Lead>,
                    Along<K::Axis, Order<Lead, K>, Lead, Dense, Everywhere>,
                    T,
                >::on(
                    |x| x.abs().narrow(),
                    |largest| largest.div(f8e4m3::LARGEST).pad().max(FLOOR),
                ),
                rows.view(),
            )
        };
        let held = contramap::<VrfTensor<f32, X, C, S, Lead>, { Transport::Direct(Tu::Sub) }, (), _>(
            device, &scales,
        );
        let codes = map(
            device,
            Map::<Dm<f8e4m3, X, C, S, Pair<Lead, K>>, Order<Lead, K>, T>::on(|x| {
                x.fp(|x| x.div(&held))
            }),
            rows.view(),
        );
        Scaled {
            codes,
            scales,
            extra: (),
        }
    }
}

impl<X, C, S, ScaleS, Lead, K>
    Quantize<
        Scaled<
            Dm<f8e4m3, X, C, S, Pair<Lead, K>>,
            Dm<f32, X, C, ScaleS, Lead>,
            { Quantization::Fp8Channel },
        >,
    > for &Dm<bf16, X, C, S, Pair<Lead, K>>
where
    X: M + 'static,
    C: M + 'static,
    S: M + 'static,
    ScaleS: M + 'static,
    Lead: M + 'static,
    K: AxisFactor + 'static,
    Contramap<VrfTensor<f32, X, C, S, Lead>, { Transport::Direct(Tu::Sub) }>:
        for<'b> Command<&'b Dm<f32, X, C, ScaleS, Lead>, Output = VrfTensor<f32, X, C, S, Lead>>,
{
    #[inline(always)]
    fn execute(
        self,
        device: &mut Device,
    ) -> Scaled<
        Dm<f8e4m3, X, C, S, Pair<Lead, K>>,
        Dm<f32, X, C, ScaleS, Lead>,
        { Quantization::Fp8Channel },
    > {
        On::<{ Tu::Main }, _>(self).execute(device)
    }
}

/// Values rounded to the codes of a narrow format, under one scale a row or a group.
#[inline(always)]
pub fn quantize<Out, A: Quantize<Out>>(device: &mut Device, args: A) -> Out {
    args.execute(device)
}
