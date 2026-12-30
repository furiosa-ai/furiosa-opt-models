//! Fixed per-tile rotary tables and attention visibility, separate from decoder weights.

use super::Chips;
pub use crate::functional::attention::flash::Span;
pub use crate::functional::attention::single::{Rotation, Visible};
use crate::modules::attention;
use furiosa_opt_std::prelude::*;
use std::fmt;

/// Rotation and visible keys of the 2,048-row tile, separately owned from decoder weights.
/// The first 1,792 rows are latent tokens; four registers and the zero class row follow them.
/// Every layer reads these same tables. They hold no latent statistics or mutable scratch.
#[derive(DeviceSend)]
pub struct Context<C: M = Chips> {
    pub rotation: Rotation<C>,
    pub visible: Visible<C>,
}

impl<C: M> fmt::Debug for Context<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("rotation", &self.rotation)
            .field("visible", &self.visible)
            .finish()
    }
}

/// Each layer borrows the tile's rotation and visibility for full attention.
pub type LayerContext<'a, C = Chips> =
    attention::Context<(), (), (&'a Rotation<C>, &'a Visible<C>)>;

impl<C: M> Context<C> {
    /// Borrow the existing tile tables without transferring or duplicating them.
    pub fn layer(&self) -> LayerContext<'_, C> {
        LayerContext {
            positions: (),
            write: (),
            read: (&self.rotation, &self.visible),
        }
    }
}
