use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Command;

/// The pass of [`scan`].
struct Scan<Axis, Lane>(PhantomData<fn() -> (Axis, Lane)>);

impl<X: M, C: M, S: M, Axis: AxisName, Lane: M + 'static>
    Command<DmTensorView<'_, i32, X, C, S, m![Axis, { Lane }]>> for Scan<Axis, Lane>
{
    type Output = DmTensor<i32, X, C, S, m![Axis, { Lane }]>;

    fn execute(
        self,
        device: &mut Device,
        values: DmTensorView<'_, i32, X, C, S, m![Axis, { Lane }]>,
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
        let mut marks = DmTensor::<i32, X, C, S, m![Axis, { Lane }]>::new();
        marks.view_mut().memset(MIDDLE, &mut device.sub);
        marks
            .view_mut()
            .tile::<m![Axis], 1, m![Axis = 1 #{!} Axis, { Lane }]>(0)
            .memset(FIRST, &mut device.sub);
        marks
            .view_mut()
            .tile::<m![Axis], 1, m![Axis = 1 #{!} Axis, { Lane }]>(const { Axis::SIZE - 1 })
            .memset(LAST, &mut device.sub);
        let ends: VrfTensor<i4, X, C, S, m![Axis, { Lane }]> = device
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
        device
            .main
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

/// The running sum of each of the eight lanes along `Axis`, in one pass of `Main`.
///
/// It is a primitive beside [`reduce`](super::reduce()), not a form of it. A step reads the sum the step
/// before left, so the steps run one after another, where a reduction's monoid combines in a tree,
/// over lanes and slices at once. And its output has the axis, where a reduction's does not.
pub fn scan<Chip, Cluster, Slice, Axis, Lane>(
    device: &mut Device,
    values: DmTensorView<'_, i32, Chip, Cluster, Slice, m![Axis, { Lane }]>,
) -> DmTensor<i32, Chip, Cluster, Slice, m![Axis, { Lane }]>
where
    Chip: M,
    Cluster: M,
    Slice: M,
    Axis: AxisName,
    Lane: M + 'static,
{
    Scan::<Axis, Lane>(PhantomData).execute(device, values)
}
