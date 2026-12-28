//! The type stubs of the `engine` module, for the type checkers of frameworks.
//!
//! `src/bin/stub.rs` writes the `.pyi` files that tell a framework's type checker every class and
//! method of the module, such as the `__init__.pyi` of the wheel's `furiosa_opt_models` package.
//! Each binding registers its stub information as an `inventory` item. Only the crate that submits
//! the items can gather them, so this crate provides `stub_info`.

use pyo3_stub_gen::{Result, StubGenConfig, StubInfo};

/// The stub information every binding of the `engine` module registers.
pub fn stub_info() -> Result<StubInfo> {
    StubInfo::from_project_root(
        "engine".into(),
        env!("CARGO_MANIFEST_DIR").into(),
        false,
        StubGenConfig::default(),
    )
}

#[cfg(test)]
mod tests {
    use pyo3::prelude::*;
    use std::collections::BTreeSet;

    /// Every class, function and constant the Python module exports has matching stub information,
    /// without opening a device.
    #[test]
    fn describes_registered_classes() -> pyo3_stub_gen::Result<()> {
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
                    .chain(module.variables.keys().copied())
                    .map(str::to_string)
                    .chain(module.submodules.iter().cloned())
                    .chain(
                        (module.module_re_exports.iter())
                            .flat_map(|exports| exports.items.iter().cloned()),
                    )
                    .collect::<BTreeSet<_>>();
                let registered = match name.strip_prefix("engine.") {
                    Some(name) => (name.split('.'))
                        .try_fold(registered.clone().into_any(), |module, name| {
                            module.getattr(name)
                        })?,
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
