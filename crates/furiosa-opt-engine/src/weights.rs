//! Type-erased model weights loaded onto a device, owned by the caller across calls.

use std::any::Any;
use std::io;

/// A model's weight tree loaded into HBM, its concrete type erased: a call of a model of another
/// type refuses it.
pub struct Weights(Box<dyn Any + Send + Sync>);

impl Weights {
    pub(crate) fn new<T: Send + Sync + 'static>(tree: T) -> Self {
        Self(Box::new(tree))
    }

    /// The weight tree of a model whose weights are `T`; refused when loaded for another model.
    pub(crate) fn of<T: 'static>(&self) -> io::Result<&T> {
        self.0.downcast_ref::<T>().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "weights were loaded for another model",
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Weights;
    use std::io;

    /// Downcasting weights to their loaded tree type succeeds; another type is refused as invalid.
    #[test]
    fn refuses_weights_loaded_for_another_model() {
        let weights = Weights::new(42u32);
        assert_eq!(*weights.of::<u32>().unwrap(), 42);
        let error = weights.of::<u64>().expect_err("wrong type must fail");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(error.to_string(), "weights were loaded for another model");
    }
}
