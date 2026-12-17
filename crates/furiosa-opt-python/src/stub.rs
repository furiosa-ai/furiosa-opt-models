//! The type stubs of the `engine` module, for the type checkers of frontends.
//!
//! `src/bin/stub.rs` writes the `.pyi` files that tell a frontend's type checker every class and
//! method of the module, such as the `__init__.pyi` of the wheel's `furiosa_opt_engine` package.
//! Each binding registers its stub information as an `inventory` item. Only the crate that submits
//! the items can gather them, so this crate provides `stub_info`.

use pyo3::Py;
use pyo3_stub_gen::generate::{FunctionDef, ParameterDefault};
use pyo3_stub_gen::{PyStubType, Result, StubGenConfig, StubInfo, TypeInfo};

use crate::sampling::PyLogitsSamplerSnapshot;

/// The stub information every binding of the `engine` module registers.
pub fn stub_info() -> Result<StubInfo> {
    let mut info = StubInfo::from_project_root(
        "engine".into(),
        env!("CARGO_MANIFEST_DIR").into(),
        false,
        StubGenConfig::default(),
    )?;
    let module = info
        .modules
        .get_mut("engine.sampling")
        .expect("sampling bindings are registered");
    for name in ["sample_batch", "sample_hbm_batch", "observe_batch"] {
        let functions = module
            .function
            .get_mut(name)
            .expect("sampling function is registered");
        let original = functions
            .first()
            .expect("sampling function has one definition")
            .clone();
        let mut dynamic = original.clone();
        dynamic.is_overload = true;
        *functions = vec![
            snapshot_overload(&original, true),
            snapshot_overload(&original, false),
            dynamic,
        ];
    }
    Ok(info)
}

/// Describe the boolean-dependent snapshot result without changing the runtime Python function.
fn snapshot_overload(original: &FunctionDef, enabled: bool) -> FunctionDef {
    let mut function = original.clone();
    function.is_overload = true;
    function.doc = "";
    let parameter = function
        .parameters
        .keyword_only
        .iter_mut()
        .find(|parameter| parameter.name == "snapshots")
        .expect("sampling functions expose snapshots");
    parameter.type_info = TypeInfo::unqualified(if enabled {
        "typing.Literal[True]"
    } else {
        "typing.Literal[False]"
    });
    parameter.type_info.import.insert("typing".into());
    if enabled {
        parameter.default = ParameterDefault::None;
    }
    function.r#return = match (function.name, enabled) {
        ("observe_batch", true) => <Vec<Py<PyLogitsSamplerSnapshot>>>::type_output(),
        ("observe_batch", false) => TypeInfo::none(),
        ("sample_batch" | "sample_hbm_batch", true) => {
            <(Vec<u32>, Vec<Py<PyLogitsSamplerSnapshot>>)>::type_output()
        }
        ("sample_batch" | "sample_hbm_batch", false) => <(Vec<u32>, ())>::type_output(),
        _ => unreachable!("only sampling functions expose snapshot overloads"),
    };
    function
}

#[cfg(test)]
mod tests {
    use pyo3::prelude::*;
    use std::collections::BTreeSet;

    /// The registered public exports and stub declarations agree, without opening a device.
    #[test]
    fn describes_registered_exports() -> pyo3_stub_gen::Result<()> {
        let info = super::stub_info()?;
        Python::initialize();
        Python::attach(|py| -> pyo3_stub_gen::Result<()> {
            let registered = PyModule::new(py, "engine")?;
            super::super::register(&registered)?;
            for (name, module) in &info.modules {
                let described = module
                    .class
                    .values()
                    .map(|class| class.name)
                    .chain(module.enum_.values().map(|enumeration| enumeration.name))
                    .chain(module.function.keys().copied())
                    .filter(|name| !name.starts_with('_'))
                    .map(str::to_string)
                    .chain(module.submodules.iter().cloned())
                    .collect::<BTreeSet<_>>();
                let registered = match name.strip_prefix("engine.") {
                    Some(name) => registered.getattr(name)?,
                    None => registered.clone().into_any(),
                };
                assert_eq!(
                    described,
                    registered
                        .getattr("__all__")?
                        .extract::<Vec<String>>()?
                        .into_iter()
                        .collect::<BTreeSet<_>>(),
                    "registered exports in {name}"
                );
            }
            Ok(())
        })
    }
}
