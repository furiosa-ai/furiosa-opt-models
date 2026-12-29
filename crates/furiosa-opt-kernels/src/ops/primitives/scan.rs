use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::primitives::method::{Main, TensorUnit};
use crate::tensor::map::ConstMapping;

/// A state carried along an axis, and what every step emits: `state = step(state, x[t])` for `t` in
/// order, with an output at every `t`.
///
/// It is a primitive beside [`Fold`](super::Fold), not a form of it:
///
/// 1. **Order.** A step reads the state the step before left, so the steps run one after another. A
///    fold's monoid is associative, so its values combine in a tree, over lanes and slices at once.
/// 2. **Type.** A scan's output has the axis and a fold's does not. As one primitive, a `keep`
///    argument would decide the shape of the output at run time.
/// 3. **Closure.** A loop over layers or chunks is a scan, so it composes like any other
///    [`Module`]. No op needs a repetition outside the six primitives.
pub struct Scan<Dst, Step = ()>(Step, PhantomData<fn() -> Dst>);

/// The running sum of every lane along `Axis`, as a [`Scan`]'s step.
pub struct Cumsum<Axis>(PhantomData<Axis>);

impl<D: Scalar, Chip: M, Axis: AxisName, Elem: M> Scan<HbmTensor<D, Chip, m![Axis, { Elem }]>> {
    /// A loop whose `step` takes the state and its place on `Axis`, and returns the next state and
    /// that place's part of the output.
    pub const fn steps<State, Part, Step>(
        step: Step,
    ) -> Scan<HbmTensor<D, Chip, m![Axis, { Elem }]>, Step>
    where
        Step: Fn(&mut Device, State, usize) -> (State, Part),
    {
        Scan(step, PhantomData)
    }
}

/// From a state, the first `count` steps. Places from `count` on are not written.
impl<D, Chip, Axis, Elem, State, Cluster, Slice, Part, Step> Module<(State, usize)>
    for Scan<HbmTensor<D, Chip, m![Axis, { Elem }]>, Step>
where
    D: MaterializableScalar,
    Chip: M,
    Axis: AxisName,
    Elem: M,
    Cluster: M,
    Slice: M,
    Part: M,
    Step: Fn(&mut Device, State, usize) -> (State, DmTensor<D, Chip, Cluster, Slice, Part>),
{
    type Output = (State, HbmTensor<D, Chip, m![Axis, { Elem }]>);

    fn forward(&self, device: &mut Device, (mut state, count): (State, usize)) -> Self::Output {
        let mut outputs = HbmTensor::new();
        for at in 0..count {
            let (next, part) = (self.0)(device, state, at);
            state = next;
            let place = outputs
                .view_mut()
                .tile::<m![Axis], 1, m![Axis = 1 #{!} Axis, { Elem }]>(at);
            part.view().to_hbm_view(&mut device.tdma, place);
        }
        (state, outputs)
    }
}

impl<Chip: M, Cluster: M, Slice: M, Axis: AxisName, Lane: M>
    Scan<DmTensor<i32, Chip, Cluster, Slice, m![Axis, { Lane }]>>
{
    /// The running sum of each of the eight lanes along `Axis`, in one pass of `Main`.
    pub const fn cumsum()
    -> Scan<DmTensor<i32, Chip, Cluster, Slice, m![Axis, { Lane }]>, Cumsum<Axis>> {
        Scan(Cumsum(PhantomData), PhantomData)
    }
}

impl<'a, Chip, Cluster, Slice, Axis, Lane>
    Module<DmTensorView<'a, i32, Chip, Cluster, Slice, m![Axis, { Lane }]>>
    for Scan<DmTensor<i32, Chip, Cluster, Slice, m![Axis, { Lane }]>, Cumsum<Axis>>
where
    Chip: M,
    Cluster: M,
    Slice: M,
    Axis: AxisName,
    Lane: ConstMapping,
{
    type Output = DmTensor<i32, Chip, Cluster, Slice, m![Axis, { Lane }]>;

    fn forward(
        &self,
        device: &mut Device,
        values: DmTensorView<'a, i32, Chip, Cluster, Slice, m![Axis, { Lane }]>,
    ) -> Self::Output {
        use BitReq::{Ignore, One};
        // The host leaves padding zero, so zero is the mark that reads no earlier sum.
        const FIRST: i32 = 0;
        const MIDDLE: i32 = 1;
        const LAST: i32 = 2;
        const { assert!(Lane::SIZE == 8, "a running sum keeps eight lanes apart") };
        const { assert!(Axis::SIZE > 1, "a running sum has two steps or more") };
        // A step that reads a sum no step wrote stalls the engine, and padding slices run too:
        // fills reach every slice, where marks loaded from a tensor leave the padding undefined.
        let mut marks = Self::Output::new();
        marks.view_mut().memset(MIDDLE, &mut device.sub);
        marks
            .view_mut()
            .tile::<m![Axis], 1, m![Axis = 1 #{!} Axis, { Lane }]>(0)
            .memset(FIRST, &mut device.sub);
        marks
            .view_mut()
            .tile::<m![Axis], 1, m![Axis = 1 #{!} Axis, { Lane }]>(const { Axis::SIZE - 1 })
            .memset(LAST, &mut device.sub);
        let ends: VrfTensor<i4, Chip, Cluster, Slice, m![Axis, { Lane }]> = device
            .main
            .begin(marks.view())
            .fetch::<m![Axis], Lane>()
            .collect::<m![Axis], Lane>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(FIRST),
                Cmp::Equal(LAST),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_log(&mut device.sub);
        Main::context(device)
            .begin(values)
            .fetch::<m![Axis], Lane>()
            .collect::<m![Axis], Lane>()
            .vector_init()
            .vector_tagged(&ends)
            .vector_cumsum(
                ClipBinaryOpI32::AddFxpSat,
                TagGuard::not_matches([One, Ignore, Ignore, Ignore]),
                TagGuard::not_matches([Ignore, One, Ignore, Ignore]),
            )
            .vector_final()
            .commit_trim::<Lane>()
            .commit()
    }
}
