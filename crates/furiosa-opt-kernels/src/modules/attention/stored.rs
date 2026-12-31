//! The cache stage over a source's keys and values, stored once and read back, and the
//! cross-attention built on it: queries projected from the input attend over the source.

use super::{Attention, History};
use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Projects and stores the source's keys and values once; later calls read them back.
#[derive(DeviceSend)]
pub struct Stored<Projection, Write, Read> {
    pub projection: Projection,
    pub write: Write,
    pub read: Read,
}

/// The source's keys and values, projected and stored into the memory.
impl<'s, 'b, 'x, E, C, K, V, Projection, Write, Read> Module<(&'x E, &'s mut &'b mut C)>
    for Stored<Projection, Write, Read>
where
    Projection: Module<&'x E, Output = (K, V)>,
    Write: for<'k> Module<(&'s mut C, &'k K, &'k V), Output = ()>,
{
    type Output = (K, V);

    fn forward(&self, device: &mut Device, (source, memory): (&'x E, &'s mut &'b mut C)) -> (K, V) {
        let (keys, values) = self.projection.forward(&mut *device, source);
        self.write.forward(device, (&mut **memory, &keys, &values));
        (keys, values)
    }
}

/// The call that writes the memory: it projects, stores and attends the source rows' keys and
/// values.
impl<'s, 'b, 'x, Q, E, C, ReadOperand, K, V, Projection, Write, Read>
    Module<((Q, (ReadOperand, &'x E)), &'s mut &'b mut C)> for Stored<Projection, Write, Read>
where
    Projection: Module<&'x E, Output = (K, V)>,
    Write: for<'k> Module<(&'s mut C, &'k K, &'k V), Output = ()>,
{
    type Output = (Q, History<K, V, ReadOperand>);

    fn forward(
        &self,
        device: &mut Device,
        ((query, (context, source)), memory): ((Q, (ReadOperand, &'x E)), &'s mut &'b mut C),
    ) -> Self::Output {
        let (keys, values) = self.forward(device, (source, memory));
        (query, History(keys, values, context))
    }
}

/// A later call reads the memory the first one wrote: the input holds what attention reads beside
/// it, and no source.
impl<'s, 'b, Q, C, ReadOperand, HistoryKeys, HistoryValues, Projection, Write, Read>
    Module<((Q, (ReadOperand, ())), &'s mut &'b mut C)> for Stored<Projection, Write, Read>
where
    Read: Module<&'s C, Output = (HistoryKeys, HistoryValues)>,
{
    type Output = (Q, History<HistoryKeys, HistoryValues, ReadOperand>);

    fn forward(
        &self,
        device: &mut Device,
        ((query, (context, ())), memory): ((Q, (ReadOperand, ())), &'s mut &'b mut C),
    ) -> Self::Output {
        let (keys, values) = self.read.forward(device, &**memory);
        (query, History(keys, values, context))
    }
}

/// A read of memory stored earlier: the state holds the layer's read of the memory, which attention
/// reads beside it, then the memory, whose keys and values attention reads where they are stored.
impl<'s, 'c, 'x, Q, D, K, V, R, Projection, Write, Read>
    Module<((Q, &'x R), &'s mut (D, &'c (K, V)))> for Stored<Projection, Write, Read>
{
    type Output = (Q, History<&'c K, &'c V, &'s D>);

    fn forward(
        &self,
        _: &mut Device,
        ((query, _), (read, memory)): ((Q, &'x R), &'s mut (D, &'c (K, V))),
    ) -> Self::Output {
        let (keys, values): &'c (K, V) = memory;
        (query, History(keys, values, &*read))
    }
}

/// A stored attention reads this call's access of its layer's memory from the env: a write of the
/// source rows or a read, beside what its attend reads, or a borrowed reader its parent reads.
impl<'x, X, E, S, Qkv, Projection, Write, Read, Attend, Project, Out> Module<(&'x X, E, S)>
    for Attention<Qkv, Stored<Projection, Write, Read>, Attend, Project>
where
    Self: Module<((&'x X, E), S), Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, (input, env, state): (&'x X, E, S)) -> Out {
        self.forward(device, ((input, env), state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    struct Projection<'t>(&'t RefCell<Vec<&'static str>>);
    struct Write<'t>(&'t RefCell<Vec<&'static str>>);
    struct Read<'t>(&'t RefCell<Vec<&'static str>>);

    impl Module<&(i32, i32)> for Projection<'_> {
        type Output = (i32, i32);

        fn forward(&self, _: &mut Device, source: &(i32, i32)) -> Self::Output {
            self.0.borrow_mut().push("project");
            *source
        }
    }

    impl Module<(&mut (i32, i32), &i32, &i32)> for Write<'_> {
        type Output = ();

        fn forward(&self, _: &mut Device, (cache, key, value): (&mut (i32, i32), &i32, &i32)) {
            self.0.borrow_mut().push("write");
            *cache = (*key, *value);
        }
    }

    impl Module<&(i32, i32)> for Read<'_> {
        type Output = (i32, i32);

        fn forward(&self, _: &mut Device, cache: &(i32, i32)) -> Self::Output {
            self.0.borrow_mut().push("read");
            *cache
        }
    }

    /// Read calls reuse encoder memory without projecting or writing the source again.
    #[test]
    fn reuses_encoder_history() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let model = Stored {
            projection: Projection(trace),
            write: Write(trace),
            read: Read(trace),
        };
        let mut caches = (0, 0);
        let (query, history) = model.forward(device, ((3, ((), &(7, 9))), &mut &mut caches));
        assert_eq!(query, 3);
        assert!(matches!(history, History(7, 9, ())));
        assert_eq!(*trace.borrow(), ["project", "write"]);
        trace.borrow_mut().clear();
        let (query, history) = model.forward(device, ((3, ((), ())), &mut &mut caches));
        assert_eq!(query, 3);
        assert!(matches!(history, History(7, 9, ())));
        assert_eq!(*trace.borrow(), ["read"]);
        assert_eq!(caches, (7, 9));
    }
}
