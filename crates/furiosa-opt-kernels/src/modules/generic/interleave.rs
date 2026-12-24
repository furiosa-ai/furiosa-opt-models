//! Layer collections applied in one fixed interleaved order, each layer with its own state slot.

use super::Collection;
use crate::Module;
use crate::modules::generic::Order;
use furiosa_opt_std::prelude::{Device, DeviceSend, unroll};
use std::marker::ConstParamTy;

/// Which collection supplies the next layer in a compiled composition.
#[derive(Clone, Copy, PartialEq, Eq, ConstParamTy)]
pub enum Branch {
    First,
    Second,
    Third,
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
    pub const POSITIONS: ([usize; FIRST], [usize; SECOND]) = {
        let positions = Order::<FIRST, SECOND>::new(ORDER).positions;
        (positions.0, positions.1)
    };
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

impl<
    's,
    X,
    P,
    Q,
    R,
    PState,
    QState,
    RState,
    PEnv: Copy,
    QEnv: Copy,
    REnv: Copy,
    const FIRST: usize,
    const SECOND: usize,
    const THIRD: usize,
    const ORDER: &'static [Branch],
>
    Module<(
        X,
        (PEnv, QEnv, REnv),
        &'s mut ([PState; FIRST], [QState; SECOND], [RState; THIRD]),
    )> for Interleave<(P, Q, R), ORDER>
where
    P: Collection<(X, PEnv, &'s mut PState), Output = X>,
    Q: Collection<(X, QEnv, &'s mut QState), Output = X>,
    R: Collection<(X, REnv, &'s mut RState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (mut hidden, env, (first, second, third)): (
            X,
            (PEnv, QEnv, REnv),
            &'s mut ([PState; FIRST], [QState; SECOND], [RState; THIRD]),
        ),
    ) -> X {
        const {
            assert!(
                P::COUNT == FIRST && Q::COUNT == SECOND && R::COUNT == THIRD,
                "one state slot for each layer"
            )
        };
        let (positions, period, groups, counts) = const {
            let order = Order::<FIRST, SECOND, THIRD>::new(ORDER);
            (
                order.positions,
                order.period,
                ORDER.len() / order.period,
                order.counts,
            )
        };
        let mut slots = (first.iter_mut(), second.iter_mut(), third.iter_mut());
        for group in 0..groups {
            let (mut a, mut b, mut c) = (0, 0, 0);
            #[unroll]
            for offset in 0..period {
                if a < counts[0] && positions.0[a] == offset {
                    let slot = slots.0.next().expect("one slot for each first layer");
                    let index = group * counts[0] + a;
                    hidden = self
                        .layers
                        .0
                        .apply(&mut *device, (hidden, env.0, slot), index);
                    a += 1;
                } else if b < counts[1] && positions.1[b] == offset {
                    let slot = slots.1.next().expect("one slot for each second layer");
                    let index = group * counts[1] + b;
                    hidden = self
                        .layers
                        .1
                        .apply(&mut *device, (hidden, env.1, slot), index);
                    b += 1;
                } else {
                    let slot = slots.2.next().expect("one slot for each third layer");
                    let index = group * counts[2] + c;
                    hidden = self
                        .layers
                        .2
                        .apply(&mut *device, (hidden, env.2, slot), index);
                    c += 1;
                }
            }
        }
        hidden
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;

    struct First;
    struct Second;
    struct Third;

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

    impl Module<(i32, i32, &mut i32)> for Third {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, step, count): (i32, i32, &mut i32)) -> i32 {
            *count += 1;
            hidden - step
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
        const THREE: &[Branch] = &[Branch::First, Branch::Third, Branch::Second, Branch::First];
        let three = Interleave::<_, THREE> {
            layers: ([First, First], [Second], [Third]),
        };
        let mut state = ([1, 10], [2], [0]);
        assert_eq!(three.forward(device, (3, ((), (), 1), &mut state)), 16);
        assert_eq!(state, ([4, 16], [6], [1]));
    }
}
