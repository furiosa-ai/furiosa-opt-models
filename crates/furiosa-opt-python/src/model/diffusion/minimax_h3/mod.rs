//! H3 binding: native API, typed generation conversion and component views.

mod components;
mod generation;
pub(super) use generation::input;
mod pipeline;

pub(super) use components::{
    AudioDecoder, AudioOutput, Component, Encoded, Output, PreparedAudio, PreparedStep,
    PreparedText, PreparedVideo, TextEncoder, Transformer, VideoDecoder, VideoDecoding,
};
use components::{floats, tensor_shape};
pub(super) use pipeline::{ComponentViews, views};
use pyo3::prelude::*;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(components::normalize_metadata, module)?)?;
    module.add_class::<Component>()?;
    module.add_class::<ComponentViews>()?;
    module.add_class::<Transformer>()?;
    module.add_class::<TextEncoder>()?;
    module.add_class::<VideoDecoder>()?;
    module.add_class::<AudioDecoder>()?;
    module.add_class::<PreparedStep>()?;
    module.add_class::<Output>()?;
    module.add_class::<PreparedText>()?;
    module.add_class::<Encoded>()?;
    module.add_class::<PreparedAudio>()?;
    module.add_class::<AudioOutput>()?;
    module.add_class::<PreparedVideo>()?;
    module.add_class::<VideoDecoding>()?;
    Ok(())
}
