//! Layer collections applied in one fixed interleaved order, each layer with its own state slot.

use super::Collection;
use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend, unroll};
use std::marker::ConstParamTy;

/// Which collection supplies the next layer in a compiled composition.
#[derive(Clone, Copy, PartialEq, Eq, ConstParamTy)]
pub enum Branch {
    First,
    Second,
}

impl Branch {
    /// The order of `N` layers whose every `period`-th layer, counting from one, is the second
    /// collection's.
    pub const fn periodic<const N: usize>(period: usize) -> [Self; N] {
        assert!(period > 0 && N.is_multiple_of(period));
        let mut order = [Self::First; N];
        let mut index = period - 1;
        while index < N {
            order[index] = Self::Second;
            index += period;
        }
        order
    }
}

/// The layers of a tuple of collections in the fixed order `ORDER`. The env and the state hold one
/// part a collection: each layer reads its collection's env and takes the next slot of its array.
#[derive(DeviceSend)]
pub struct Interleave<C, const ORDER: &'static [Branch]> {
    pub layers: C,
}

impl<A, B, const FIRST: usize, const SECOND: usize, const ORDER: &'static [Branch]>
    Interleave<([A; FIRST], [B; SECOND]), ORDER>
{
    /// Positions in the complete composition, in each collection's storage order.
    pub const POSITIONS: ([usize; FIRST], [usize; SECOND]) =
        { Order::<FIRST, SECOND>::new(ORDER).positions };
}

// Repeated periods stay rolled; each period is unrolled for its layer types. Device code reads
// the order through constant positions; a slice constant does not lower.
impl<
    's,
    X,
    P,
    Q,
    PState,
    QState,
    PEnv: Copy,
    QEnv: Copy,
    const FIRST: usize,
    const SECOND: usize,
    const ORDER: &'static [Branch],
> Module<(X, (PEnv, QEnv), &'s mut ([PState; FIRST], [QState; SECOND]))>
    for Interleave<(P, Q), ORDER>
where
    P: Collection<(X, PEnv, &'s mut PState), Output = X>,
    Q: Collection<(X, QEnv, &'s mut QState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (mut hidden, (first_env, second_env), (first, second)): (
            X,
            (PEnv, QEnv),
            &'s mut ([PState; FIRST], [QState; SECOND]),
        ),
    ) -> X {
        const {
            assert!(
                P::COUNT == FIRST && Q::COUNT == SECOND,
                "one state slot for each layer"
            )
        };
        let (positions, period, groups, counts) = const {
            let order = Order::<FIRST, SECOND>::new(ORDER);
            (
                order.positions.0,
                order.period,
                ORDER.len() / order.period,
                order.counts,
            )
        };
        let (mut first, mut second) = (first.iter_mut(), second.iter_mut());
        for group in 0..groups {
            let (mut a, mut b) = (0, 0);
            #[unroll]
            for offset in 0..period {
                match a < counts[0] && positions[a] == offset {
                    true => {
                        let slot = first.next().expect("one slot for each first layer");
                        let index = group * counts[0] + a;
                        hidden =
                            self.layers
                                .0
                                .apply(&mut *device, (hidden, first_env, slot), index);
                        a += 1;
                    }
                    false => {
                        let slot = second.next().expect("one slot for each second layer");
                        let index = group * counts[1] + b;
                        hidden =
                            self.layers
                                .1
                                .apply(&mut *device, (hidden, second_env, slot), index);
                        b += 1;
                    }
                }
            }
        }
        hidden
    }
}

/// Each layer's position in an interleaved order, per collection, and the order's period.
pub(crate) struct Order<const A: usize, const B: usize> {
    pub positions: ([usize; A], [usize; B]),
    pub period: usize,
    pub counts: [usize; 2],
}

impl<const A: usize, const B: usize> Order<A, B> {
    pub(crate) const fn new(order: &[Branch]) -> Self {
        assert!(order.len() == A + B);
        let mut table = Self {
            positions: ([0; A], [0; B]),
            period: 1,
            counts: [0; 2],
        };
        let mut counts = [0; 2];
        let mut index = 0;
        while index < order.len() {
            let branch = order[index] as usize;
            let position = counts[branch];
            match order[index] {
                Branch::First => table.positions.0[position] = index,
                Branch::Second => table.positions.1[position] = index,
            }
            counts[branch] += 1;
            index += 1;
        }
        assert!(counts[0] == A && counts[1] == B);
        while table.period < order.len() {
            let mut equal = order.len().is_multiple_of(table.period);
            index = table.period;
            while index < order.len() {
                equal = equal && order[index] as usize == order[index % table.period] as usize;
                index += 1;
            }
            if equal {
                break;
            }
            table.period += 1;
        }
        index = 0;
        while index < table.period && index < order.len() {
            table.counts[order[index] as usize] += 1;
            index += 1;
        }
        table
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;

    struct First;
    struct Second;

    impl Module<(i32, (), &mut i32)> for First {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, (), state): (i32, (), &mut i32)) -> i32 {
            *state += hidden;
            *state
        }
    }

    impl Module<(i32, (), &mut i32)> for Second {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, (), state): (i32, (), &mut i32)) -> i32 {
            *state *= hidden;
            *state
        }
    }

    /// Interleaving gives each layer its collection's env and the next slot of its collection's
    /// state, in order.
    #[test]
    fn preserves_interleaved_states() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        const ORDER: &[Branch] = &[Branch::First, Branch::Second, Branch::First];
        type Model = Interleave<([First; 2], [Second; 1]), ORDER>;
        const { assert!(matches!(Model::POSITIONS, ([0, 2], [1]))) };
        let model = Model {
            layers: ([First, First], [Second]),
        };
        let mut state = ([1, 10], [2]);
        assert_eq!(model.forward(device, (3, ((), ()), &mut state)), 18);
        assert_eq!(state, ([4, 18], [8]));
        let empty = Interleave::<([First; 0], [Second; 0]), { &[] }> { layers: ([], []) };
        assert_eq!(empty.forward(device, (3, ((), ()), &mut ([], []))), 3);
        let second_only = Interleave::<([First; 0], _), { &[Branch::Second] }> {
            layers: ([], [Second]),
        };
        let mut state = ([], [2]);
        assert_eq!(second_only.forward(device, (3, ((), ()), &mut state)), 6);
        assert_eq!(state, ([], [6]));
    }
}
