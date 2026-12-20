//! Mechanical exposure of the Engine's typed model profile data.

use furiosa_opt_engine::diffusion as engine;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pymethods};

#[gen_stub_pyclass_enum]
#[pyclass(
    frozen,
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    module = "engine.diffusion"
)]
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Model {
    H3,
    Wan21,
    Wan22,
}

impl From<engine::Model> for Model {
    fn from(model: engine::Model) -> Self {
        match model {
            engine::Model::H3 => Self::H3,
            engine::Model::Wan21 => Self::Wan21,
            engine::Model::Wan22 => Self::Wan22,
        }
    }
}
impl From<Model> for engine::Model {
    fn from(model: Model) -> Self {
        match model {
            Model::H3 => Self::H3,
            Model::Wan21 => Self::Wan21,
            Model::Wan22 => Self::Wan22,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Model {
    #[staticmethod]
    fn wan(boundary_ratio: Option<f64>) -> PyResult<Self> {
        engine::Model::wan(boundary_ratio)
            .map(Self::from)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }

    #[getter]
    #[gen_stub(override_return_type(type_repr = "H3Profile | WanProfile"))]
    fn profile(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        profile(py, engine::Model::from(*self).profile())
    }
}

#[gen_stub_pyclass]
#[pyclass(frozen, get_all, module = "engine.diffusion")]
pub(super) struct H3Profile {
    pub chips: usize,
    pub revision: String,
    pub names: (String, String, String, String),
    pub noise_shapes: ((usize, usize, usize, usize, usize), (usize, usize, usize)),
    pub row_shapes: ((usize, usize), (usize, usize)),
    pub output_shape: (usize, usize, usize, usize, usize),
    pub rates: (usize, usize),
    pub steps: usize,
    pub max_text_tokens: usize,
}

#[gen_stub_pyclass]
#[pyclass(frozen, get_all, module = "engine.diffusion")]
pub(super) struct WanProfile {
    pub chips: usize,
    pub frames: (usize, usize),
    pub output_size: (usize, usize),
    pub max_steps: usize,
    pub steps: usize,
    pub flow_shift: f64,
    pub guidance: f32,
    pub guidance_2: Option<f32>,
    pub boundary_ratio: Option<f64>,
}

#[gen_stub_pymethods]
#[pymethods]
impl WanProfile {
    fn noise_shape(&self, num_frames: usize) -> PyResult<(usize, usize, usize, usize)> {
        let model = if self.boundary_ratio.is_some() {
            engine::Model::Wan22
        } else {
            engine::Model::Wan21
        };
        let engine::Profile::Wan(profile) = model.profile() else {
            unreachable!()
        };
        let [c, t, h, w] = profile
            .noise_shape(num_frames)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        Ok((c, t, h, w))
    }
}

pub(super) fn profile(py: Python<'_>, value: engine::Profile) -> PyResult<Py<PyAny>> {
    match value {
        engine::Profile::H3(value) => {
            let [b, c, t, h, w] = value.noise_shapes.0;
            let [a, n, d] = value.noise_shapes.1;
            let [ob, oc, ot, oh, ow] = value.output_shape;
            let [fps, sample_rate] = value.rates;
            let [transformer, text, video, audio] = value.names;
            Ok(Py::new(
                py,
                H3Profile {
                    chips: value.chips,
                    revision: value.revision.into(),
                    names: (transformer.into(), text.into(), video.into(), audio.into()),
                    noise_shapes: ((b, c, t, h, w), (a, n, d)),
                    row_shapes: (
                        (value.row_shapes.0[0], value.row_shapes.0[1]),
                        (value.row_shapes.1[0], value.row_shapes.1[1]),
                    ),
                    output_shape: (ob, oc, ot, oh, ow),
                    rates: (fps, sample_rate),
                    steps: value.steps,
                    max_text_tokens: value.max_text_tokens,
                },
            )?
            .into_any())
        }
        engine::Profile::Wan(value) => Ok(Py::new(
            py,
            WanProfile {
                chips: value.chips,
                frames: (value.frames[0], value.frames[1]),
                output_size: (value.output_size[0], value.output_size[1]),
                max_steps: value.max_steps,
                steps: value.steps,
                flow_shift: value.flow_shift,
                guidance: value.guidance,
                guidance_2: value.guidance_2,
                boundary_ratio: value.boundary_ratio,
            },
        )?
        .into_any()),
    }
}
