//! A cache stage that appends this call's keys and values to the history, storing them only
//! when the cache is writable.

use super::{Attention, Context, History, Positioned};
use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// History with this call's K/V appended: stored before reading when the cache is writable,
/// joined to the read history when it is read-only.
#[derive(DeviceSend)]
pub struct Appended<Write, Read, Join> {
    pub write: Write,
    pub read: Read,
    pub join: Join,
}

/// A call that stores its keys and values: the state is the layer's view of its cache; the input
/// holds which history attention reads and where this call's keys and values go.
impl<'s, 'b, 'x, Q, K, V, C, W, R, HistoryKeys, HistoryValues, Write, Read, Join>
    Module<(((Q, K, V), (&'x R, &'x W)), &'s mut &'b mut C)> for Appended<Write, Read, Join>
where
    Write: for<'w, 'k> Module<(&'w mut C, &'x W, &'k K, &'k V), Output = ()>,
    Read: for<'r> Module<(&'r C, &'x R), Output = (HistoryKeys, HistoryValues)>,
{
    type Output = (Q, History<HistoryKeys, HistoryValues, &'x R>);

    fn forward(
        &self,
        device: &mut Device,
        (((query, keys, values), (read, slots)), cache): (
            ((Q, K, V), (&'x R, &'x W)),
            &'s mut &'b mut C,
        ),
    ) -> Self::Output {
        self.write
            .forward(&mut *device, (&mut **cache, slots, &keys, &values));
        let (keys, values) = self.read.forward(device, (&**cache, read));
        (query, History(keys, values, read))
    }
}

/// A call that reads the cache only: its keys and values join the read history unstored.
impl<
    's,
    'b,
    'x,
    Q,
    K,
    V,
    C,
    R,
    HistoryKeys,
    HistoryValues,
    JoinedKeys,
    JoinedValues,
    Write,
    Read,
    Join,
> Module<(((Q, K, V), (&'x R, ())), &'s mut &'b mut C)> for Appended<Write, Read, Join>
where
    Read: for<'r> Module<(&'r C, &'x R), Output = (HistoryKeys, HistoryValues)>,
    Join: for<'k> Module<
            (&'k HistoryKeys, &'k HistoryValues, &'k K, &'k V),
            Output = (JoinedKeys, JoinedValues),
        >,
{
    type Output = (Q, History<JoinedKeys, JoinedValues, &'x R>);

    fn forward(
        &self,
        device: &mut Device,
        (((query, keys, values), (read, ())), cache): (((Q, K, V), (&'x R, ())), &'s mut &'b mut C),
    ) -> Self::Output {
        let (past_keys, past_values) = self.read.forward(&mut *device, (&**cache, read));
        let (keys, values) = self
            .join
            .forward(device, (&past_keys, &past_values, &keys, &values));
        (query, History(keys, values, read))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    struct Store<'t>(&'t RefCell<Vec<&'static str>>);
    struct Read<'t>(&'t RefCell<Vec<&'static str>>);
    struct Join<'t>(&'t RefCell<Vec<&'static str>>);

    impl Module<(&mut i32, &(), &i32, &i32)> for Store<'_> {
        type Output = ();

        fn forward(&self, _: &mut Device, (cache, _, key, value): (&mut i32, &(), &i32, &i32)) {
            self.0.borrow_mut().push("write");
            *cache = key + value;
        }
    }

    impl Module<(&i32, &())> for Read<'_> {
        type Output = (i32, i32);

        fn forward(&self, _: &mut Device, (cache, _): (&i32, &())) -> Self::Output {
            self.0.borrow_mut().push("read");
            (*cache, cache + 1)
        }
    }

    impl Module<(&i32, &i32, &i32, &i32)> for Join<'_> {
        type Output = (i32, i32);

        fn forward(
            &self,
            _: &mut Device,
            (past_key, past_value, key, value): (&i32, &i32, &i32, &i32),
        ) -> Self::Output {
            self.0.borrow_mut().push("join");
            (past_key + key, past_value + value)
        }
    }

    /// Writable history includes the update; read-only history includes current K/V without mutation.
    #[test]
    fn preserves_shared_history() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let model = Appended {
            write: Store(trace),
            read: Read(trace),
            join: Join(trace),
        };
        let mut cache = 0;
        let (query, history) = model.forward(device, (((1, 2, 3), (&(), &())), &mut &mut cache));
        assert_eq!(query, 1);
        assert!(matches!(history, History(5, 6, _)));
        assert_eq!(*trace.borrow(), ["write", "read"]);
        trace.borrow_mut().clear();
        let (query, history) = model.forward(device, (((1, 2, 3), (&(), ())), &mut &mut cache));
        assert_eq!(query, 1);
        assert!(matches!(history, History(7, 9, _)));
        assert_eq!(*trace.borrow(), ["read", "join"]);
        assert_eq!(cache, 5);
    }
}

/// An appended attention reads its context from the env, whose write operand is where this call
/// stores its keys and values, or `()` for a call that only reads.
impl<
    'x,
    'e,
    X,
    PositionOperand,
    WriteOperand: Copy,
    ReadOperand,
    S,
    Projection,
    Position,
    Write,
    Read,
    Join,
    Attend,
    Project,
    Out,
>
    Module<(
        &'x X,
        &'e Context<PositionOperand, WriteOperand, ReadOperand>,
        S,
    )> for Attention<Positioned<Projection, Position>, Appended<Write, Read, Join>, Attend, Project>
where
    Self: Module<
            (
                (
                    (
                        (&'x X, &'e PositionOperand),
                        (&'e ReadOperand, WriteOperand),
                    ),
                    (),
                ),
                S,
            ),
            Output = Out,
        >,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        (input, context, state): (
            &'x X,
            &'e Context<PositionOperand, WriteOperand, ReadOperand>,
            S,
        ),
    ) -> Self::Output {
        self.forward(
            device,
            (
                (
                    ((input, &context.positions), (&context.read, context.write)),
                    (),
                ),
                state,
            ),
        )
    }
}

/// With the routing mask its layer reads, beside the context, the projections read it too.
impl<
    'x,
    'm,
    'e,
    X,
    M,
    PositionOperand,
    WriteOperand: Copy,
    ReadOperand,
    S,
    Projection,
    Position,
    Write,
    Read,
    Join,
    Attend,
    Project,
    Out,
>
    Module<(
        &'x X,
        (
            &'m M,
            &'e Context<PositionOperand, WriteOperand, ReadOperand>,
        ),
        S,
    )> for Attention<Positioned<Projection, Position>, Appended<Write, Read, Join>, Attend, Project>
where
    Self: Module<
            (
                (
                    (
                        ((&'x X, &'m M), &'e PositionOperand),
                        (&'e ReadOperand, WriteOperand),
                    ),
                    &'m M,
                ),
                S,
            ),
            Output = Out,
        >,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        (input, (mask, context), state): (
            &'x X,
            (
                &'m M,
                &'e Context<PositionOperand, WriteOperand, ReadOperand>,
            ),
            S,
        ),
    ) -> Self::Output {
        self.forward(
            device,
            (
                (
                    (
                        ((input, mask), &context.positions),
                        (&context.read, context.write),
                    ),
                    mask,
                ),
                state,
            ),
        )
    }
}
