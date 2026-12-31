//! The seven primitives an op is written in. Each is one function, and each call of it one command
//! of the hardware, or one for each tensor of a batch.
//!
//! | Primitive | What it computes | Where |
//! |---|---|---|
//! | [`contramap()`] | Nothing: its destination names where every value comes from | DMA, switch, registers, chips |
//! | [`map`] | A function of every value | One vector-engine pass |
//! | [`zip_with()`] | A function of the values of two tensors at one place | One vector-engine pass |
//! | [`reduce()`] | An axis combined under a [`ReduceOp`](furiosa_opt_std::prelude::ReduceOp) | One vector-engine pass |
//! | [`contract()`] | The products of two tensors, summed over the axes they share | One contraction |
//! | [`scan`] | The running sum along an axis | One vector-engine pass |
//! | [`flat_map`] | The rows that indices name at run time, read or written | DMA |
//!
//! A primitive takes the device, then what to compute, then its operands and where the result goes.
//! What moves values is named by types alone: `contramap::<Dst, { Transport::Tdma }, (), _>(device,
//! &source)`. What computes takes its pass as a value, which holds the stage function over a
//! [`VectorTensor`](furiosa_opt_std::prelude::VectorTensor):
//! `map(device, Map::<Roots>::on(|x| x.rsqrt()), source.view())`.
//! Stage functions compose inside one pass: `|x| x.mul(inverse).mul1(gain)` is still one command.
//!
//! A pass whose order is not that of its destination names its
//! [`Packets`](order::Packets), and one that `Main` does not run, its unit.
//!
//! A caller takes from [`hardware`], which the seven are written over, two vocabularies: [`order`],
//! how a pass reads and lays its packets, and [`tag`], which of its values an operand reaches. Only
//! a primitive runs a pass.

#![deny(clippy::arbitrary_source_item_ordering)]

pub(crate) use command::Command;
pub use contract::{Contract, contract};
pub(crate) use contramap::Contramap;
pub use contramap::contramap;
pub use flat_map::{Entry, Keyed, Lengths, flat_map};
pub use hardware::engine::{Prefix, Transport};
pub use hardware::ve::tag;
pub use map::{Map, map};
pub use reduce::{Reduce, reduce};
pub use scan::scan;
pub use zip_with::{ZipWith, zip_with};

pub mod contract;
pub mod contramap;
mod flat_map;
pub mod hardware;
mod map;
pub mod reduce;
mod scan;
pub mod zip_with;

/// The order in which a pass reads its packets, and how it lays them where it ends.
pub mod order {
    pub(crate) use super::hardware::ve::{Argument, Lanes, Looked, Narrowed, Own, ReadAs, Routed};
    pub use super::hardware::ve::{Dense, Interleaved, Packets, Turned};
}

/// What the signature of a stage function names: the stages a stream has passed, and what it stashes.
pub(crate) mod stage {
    pub(crate) use furiosa_opt_std::prelude::stage::{
        CanTransitionTo, Fp, Stage, Standalone, VeOrder, Widen,
    };
    pub(crate) use furiosa_opt_std::prelude::{Stash, StashState, VeTensorShape, VectorInitTensor};
}

mod command {
    use furiosa_opt_std::prelude::Device;

    /// What a primitive runs for the arguments `Args`. A caller names the primitive's function: this
    /// trait is out of its reach, so no type beside the primitives is a command.
    pub trait Command<Args> {
        type Output;

        fn execute(self, device: &mut Device, args: Args) -> Self::Output;
    }
}
