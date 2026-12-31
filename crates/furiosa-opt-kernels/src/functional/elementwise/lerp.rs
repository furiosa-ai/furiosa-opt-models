//! Linear interpolation between the leading elements of two tensors.

use super::{Flat, Part, Window};
use crate::primitives::{Transport, ZipWith, contramap, zip_with};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// The weight of an interpolation, padded to eight cells.
pub type Weight = HbmTensor<f32, m![1], m![1 # 8]>;

#[derive(Clone, Debug)]
struct Planes<P, S>(PhantomData<(P, S)>);

impl<P: M + 'static, S: M + 'static> AxisName for Planes<P, S> {
    const NAME: Ident = Ident::new("Planes");

    const SIZE: usize = {
        assert!(S::SIZE > 0 && (P::SIZE == S::SIZE || P::SIZE == 2 * S::SIZE));
        P::SIZE / S::SIZE
    };
}

type Width<S> = Symbol<Flat<S>>;
type Plane<P, S> = Symbol<Planes<P, S>>;
type Extent<S> = Symbol<Window<S>>;
type Segment<S> = Symbol<Part<S>>;

type Batch<S> =
    m![{Width<S>} / ({Extent<S>}) = 1 # ({Width<S>} / ({Extent<S>})), {Width<S>} % ({Extent<S>})];

type BatchMut<S> = m![
    {Width<S>} / ({Extent<S>}) = 1 #{!} ({Width<S>} / ({Extent<S>})),
    {Width<S>} % ({Extent<S>})
];
type Slices<S> = m![{Width<S>} % ({Extent<S>}) / ({Segment<S>}) # 256];
type Elements<S> = m![{Width<S>} % ({Segment<S>})];
type Rows<S> = DmTensor<f32, m![1], m![1 # 2], Slices<S>, Elements<S>>;
type Registers<S> = VrfTensor<f32, m![1], m![1 # 2], Slices<S>, Elements<S>>;

/// `start + weight * (toward - start)` in FP32, over the first `S` elements of `[toward, start]`.
#[inline(always)]
pub fn lerp<P: M + 'static, S: M + 'static>(
    device: &mut Device,
    (ends, weight): (&[HbmTensor<f32, m![1], P>; 2], &Weight),
) -> HbmTensor<f32, m![1], S> {
    let mut result = HbmTensor::<f32, m![1], m![{Width<S>}]>::new();
    for index in 0..S::SIZE / Window::<S>::SIZE {
        // Indexed borrows, since `each_ref` builds raw pointers that device code cannot lower.
        let [toward, start]: [Rows<S>; 2] = [&ends[0], &ends[1]].map(|end| {
            // SAFETY: Planes splits the same contiguous cells into whole planes of `S`.
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                unsafe { end.view().reshape::<m![1], m![{Plane<P, S>}, {Width<S>}]>() }
                    .tile::<m![{Plane<P, S>}], 1, m![
                        {Plane<P, S>} = 1 # ({Plane<P, S>}),
                        {Width<S>}
                    ]>(0)
                    .tile::<m![{Width<S>} / ({Extent<S>})], 1, m![
                        {Plane<P, S>} = 1 # ({Plane<P, S>}),
                        {Batch<S>}
                    ]>(index),
            )
        });
        let start = contramap::<Registers<S>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            start.view(),
        );
        let weight = contramap::<
            DmTensor<f32, m![1], m![1 # 2], Slices<S>, m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, weight);
        let weight =
            contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                weight.view(),
            );
        let output = zip_with(
            &mut *device,
            ZipWith::<Rows<S>>::on(|x, (start, weight)| x.sub(start).mul(weight)),
            (toward.view(), (&start, &weight)),
        );
        let output = zip_with(
            &mut *device,
            ZipWith::<Rows<S>>::on(|x, start| x.add(start)),
            (output.view(), &start),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                output.view(),
                result
                    .view_mut()
                    .tile::<m![{Width<S>} / ({Extent<S>})], 1, BatchMut<S>>(index),
            ),
        );
    }
    // SAFETY: only the grouping changes; contiguous element order is preserved.
    unsafe { result.reshape() }
}
