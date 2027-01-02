//! The decoders' trees.

mod deepseek_v4;
mod deepseek_v41;
mod dense;
mod gemma4;
mod mistral_nemo;
mod muse_glimmer;

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

/// The layers of two kinds, each loaded at its position among them all.
fn interleaved<A: Load, B: Load, const M: usize, const N: usize>(
    loader: &mut Loader<'_>,
    (first, second): ([usize; M], [usize; N]),
) -> Result<([A; M], [B; N]), Error> {
    fn at<T: Load, const N: usize>(
        loader: &mut Loader<'_>,
        positions: [usize; N],
    ) -> Result<[T; N], Error> {
        let mut children = Children::default();
        let layers = (positions.iter())
            .map(|position| {
                let segment = position.to_string();
                children.ask(loader.field(&segment, T::load))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let layers = children.node(layers.into_iter().collect::<Option<Vec<T>>>())?;
        Ok(layers.try_into().ok().expect("one layer per position"))
    }

    loader.strict(|l| {
        let mut children = Children::default();
        let first = children.ask(at(l, first))?;
        let second = children.ask(at(l, second))?;
        children.node(first.zip(second))
    })
}
