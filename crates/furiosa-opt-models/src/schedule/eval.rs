//! Direct device [`Eval`] interpreter wrapping each op in `Device::scope("op:{}")`.

use furiosa_opt_std::prelude::Device;

use super::position::{
    CountCarrier, CountProjection, CountRange, DeviceScalarCount, Index, Range, ScalarCount,
    StagedCount,
};
use super::quote::{DescribeOp, TensorDesc, ToMapping};
use super::sequencer::{
    EmptyTensor, EvalRepr, Handle, LoopAxis, OpArgs, OpOut, Sequencer, ValId, Value,
};

#[repr(transparent)]
#[derive(Debug, Default)]
pub struct EvalValue<T>(pub(super) T);

/// Device-side [`Sequencer`] executing `crate::Op` leaves inside scoped vISA blocks.
pub struct Eval<'d> {
    pub device: &'d mut Device,
}

impl<'d> Eval<'d> {
    pub fn new(device: &'d mut Device) -> Self {
        Self { device }
    }

    pub fn wrap<T: TensorDesc>(val: T) -> Handle<Self, T> {
        Handle(EvalValue(val))
    }

    pub fn unwrap<T: TensorDesc>(handle: Handle<Self, T>) -> T {
        handle.0.0
    }
}

impl EvalRepr for Eval<'_> {
    fn unwrap_ref<T: TensorDesc>(handle: &Handle<Self, T>) -> &T {
        &handle.0.0
    }

    fn unwrap_val<T: TensorDesc>(handle: Handle<Self, T>) -> T {
        handle.0.0
    }

    fn wrap_val<T: TensorDesc>(val: T) -> Handle<Self, T> {
        Handle(EvalValue(val))
    }
}

impl<E: ToMapping> CountRange<StagedCount<E>> for Eval<'_> {
    fn count_range<Axis>(
        handle: &Handle<Self, StagedCount<E>>,
        projection: CountProjection,
        upper: usize,
    ) -> Range<Axis> {
        let index = projection.index();
        assert!(
            index < StagedCount::<E>::EXTENT,
            "count projection index {index} exceeds carrier extent {}",
            StagedCount::<E>::EXTENT,
        );
        let raw = Self::unwrap_ref(handle).count_at(index);
        Range::bounded_count(raw, ValId(0), projection, upper)
    }
}

impl CountRange<DeviceScalarCount> for Eval<'_> {
    fn count_range<Axis>(
        handle: &Handle<Self, DeviceScalarCount>,
        projection: CountProjection,
        upper: usize,
    ) -> Range<Axis> {
        let raw = Self::unwrap_ref(handle).as_usize();
        Range::device_count(raw, ValId(0), projection, upper)
    }
}

impl Sequencer for Eval<'_> {
    type Repr<T: TensorDesc> = EvalValue<T>;

    fn empty<T: EmptyTensor>(&mut self) -> Handle<Self, T> {
        Handle(EvalValue(T::empty()))
    }

    fn op<O, A>(&mut self, op: O, args: A) -> <O::Output as OpOut<Self>>::Handles
    where
        A: OpArgs<Self>,
        O: crate::Op<A::Raw> + DescribeOp<A::Raw>,
        O::Output: OpOut<Self>,
    {
        let raw = args.into_raw();
        self.device
            .scope("op:{}", |device| op.forward(device, raw))
            .wrap_eval()
    }

    fn fold<Axis, V>(
        &mut self,
        range: Range<Axis>,
        init: V,
        mut body: impl FnMut(&mut Self, Index<Axis>, V) -> V,
    ) -> V
    where
        Axis: LoopAxis,
        V: Value<Self>,
    {
        let start = range.start.value();
        let end = range.end.value();
        let mut acc = init;
        for step in start..end {
            acc = body(self, Index::loop_var(step, Axis::VAR), acc);
        }
        acc
    }

    fn branch<Axis, V>(
        &mut self,
        range: Range<Axis>,
        threshold: usize,
        input: V,
        then_arm: impl FnOnce(&mut Self, V) -> V,
        else_arm: impl FnOnce(&mut Self, V) -> V,
    ) -> V
    where
        Axis: LoopAxis<Base = Axis>,
        V: Value<Self>,
    {
        if range.len() <= threshold {
            then_arm(self, input)
        } else {
            else_arm(self, input)
        }
    }
}
