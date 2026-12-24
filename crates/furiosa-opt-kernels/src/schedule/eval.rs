//! Direct device [`Eval`] interpreter wrapping each step in `Device::scope("op:{}")`.

use furiosa_opt_std::prelude::{Device, HbmTensor, MaterializableScalar};

use super::position::{
    Axis, Condition, CountCarrier, CountProjection, CountRange, DeviceScalarCount, Index, Layer,
    Range, ScalarCount, StagedCount,
};
use super::sequencer::{Args, Carry, EvalRepr, Handle, Output, Sequencer, ValId};
use crate::Module;
use crate::ops::describe::Describe;
use crate::tensor::describe::{Alloc, ScalarTag, TensorDesc};
use crate::tensor::map::ToMapping;
use crate::tensor::memory::{Hbm, StackedTensor};

/// Concrete value wrapper carried by [`Eval`] handles.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EvalValue<T>(pub(super) T);

/// Device-side [`Sequencer`] executing [`Module`] leaves inside scoped vISA blocks.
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

    fn unwrap_mut<T: TensorDesc>(handle: &mut Handle<Self, T>) -> &mut T {
        &mut handle.0.0
    }

    fn unwrap_val<T: TensorDesc>(handle: Handle<Self, T>) -> T {
        handle.0.0
    }

    fn wrap_val<T: TensorDesc>(val: T) -> Handle<Self, T> {
        Handle(EvalValue(val))
    }
}

impl<E: ToMapping> CountRange<StagedCount<E>> for Eval<'_> {
    fn count_range<A>(
        handle: &Handle<Self, StagedCount<E>>,
        projection: CountProjection,
        upper: usize,
    ) -> Range<A> {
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
    fn count_range<A>(
        handle: &Handle<Self, DeviceScalarCount>,
        projection: CountProjection,
        upper: usize,
    ) -> Range<A> {
        let raw = Self::unwrap_ref(handle).as_usize();
        Range::device_count(raw, ValId(0), projection, upper)
    }
}

impl Sequencer for Eval<'_> {
    type Mem = Hbm;
    type Value<T: TensorDesc> = EvalValue<T>;

    fn empty<T: Alloc>(&mut self) -> Handle<Self, T> {
        Handle(EvalValue(T::alloc()))
    }

    fn param<'a, D, C, E>(
        &mut self,
        tensor: &'a HbmTensor<D, C, E>,
    ) -> Handle<Self, &'a HbmTensor<D, C, E>>
    where
        D: ScalarTag + MaterializableScalar,
        C: ToMapping + 'static,
        E: ToMapping + 'static,
    {
        Handle(EvalValue(tensor))
    }

    fn layer_param<const N: usize, D, C, E>(
        &mut self,
        stacked: &StackedTensor<D, C, E, N>,
        layer: Index<Layer>,
    ) -> Handle<Self, HbmTensor<D, C, E>>
    where
        D: ScalarTag + MaterializableScalar,
        C: ToMapping + 'static,
        E: ToMapping + 'static,
    {
        Handle(EvalValue(stacked.layer(layer.value())))
    }

    fn step<M, A>(&mut self, module: &M, args: A) -> <M::Output as Output<Self>>::Handles
    where
        A: Args<Self>,
        M: Module<A::Raw> + Describe<A::Raw>,
        M::Output: Output<Self>,
    {
        let raw = args.into_raw();
        self.device
            .scope("op:{}", |device| module.forward(device, raw))
            .wrap_eval()
    }

    fn fold<A, V>(
        &mut self,
        range: Range<A>,
        init: V,
        mut body: impl FnMut(&mut Self, Index<A>, V) -> V,
    ) -> V
    where
        A: Axis,
        V: Carry<Self>,
    {
        let start = range.start.value();
        let end = range.end.value();
        let count = if start == 0 {
            end
        } else if end > start {
            end - start
        } else {
            0
        };
        let mut acc = init;
        for step in 0..count {
            let cur = if start == 0 { step } else { start + step };
            acc = body(self, Index::loop_var(cur, A::VAR), acc);
        }
        acc
    }

    fn branch<A, I, O>(
        &mut self,
        cond: Condition<A>,
        input: I,
        then_arm: impl FnOnce(&mut Self, I) -> O,
        else_arm: impl FnOnce(&mut Self, I) -> O,
    ) -> O
    where
        A: Axis,
        I: Carry<Self>,
        O: Carry<Self>,
    {
        if cond.eval() {
            then_arm(self, input)
        } else {
            else_arm(self, input)
        }
    }
}
