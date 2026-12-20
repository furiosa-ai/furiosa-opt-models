//! Write the engine's type stubs into its Python package.

use pyo3_stub_gen::pyproject::PyProject;
use std::{env, fs, io, path::Path, process::Command};

fn main() -> pyo3_stub_gen::Result<()> {
    let mut ruff = None;
    let mut arguments = env::args_os().skip(1);
    while let Some(argument) = arguments.next() {
        if argument == "--ruff" {
            let value = arguments
                .next()
                .filter(|value| !value.is_empty())
                .ok_or_else(|| io::Error::other("--ruff requires a program path"))?;
            ruff = Some(value);
        } else {
            return Err(io::Error::other(format!(
                "unexpected argument: {}",
                argument.to_string_lossy()
            ))
            .into());
        }
    }
    let info = furiosa_opt_python::stub_info()?;
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    // The wheel's pyproject sits in the engine's directory and builds this package.
    let project = PyProject::parse_toml(
        manifest
            .with_file_name("furiosa-opt-engine")
            .join("pyproject.toml"),
    )?;
    let (package, _) = project
        .module_name()
        .rsplit_once('.')
        .ok_or_else(|| io::Error::other("the extension needs a package"))?;
    let directory = project
        .python_source()
        .ok_or_else(|| io::Error::other("maturin needs python-source"))?
        .join(package);
    let patch = |text: String, anchor: &str, replacement: &str| {
        assert_eq!(text.matches(anchor).count(), 1, "stub anchor: {anchor}");
        text.replacen(anchor, replacement, 1)
    };
    let mut paths = Vec::new();
    for (name, module) in &info.modules {
        // Attribute docstrings indent their blank lines too, which ruff refuses.
        let mut text: String = module
            .format_with_config(false)
            .lines()
            .flat_map(|line| [line.trim_end(), "\n"])
            .collect();
        // Native classes that permit subclasses are disjoint bases for type checkers.
        for class in module.class.values().filter(|class| class.subclass) {
            if !text.lines().any(|line| line == "import typing_extensions") {
                text = patch(
                    text,
                    "\n__all__ = [",
                    "\nimport typing_extensions\n\n__all__ = [",
                );
            }
            let suffix = if class.bases.is_empty() { ":" } else { "(" };
            let anchor = format!("\nclass {}{suffix}", class.name);
            let replacement = format!("\n@typing_extensions.disjoint_base{anchor}");
            text = patch(text, &anchor, &replacement);
        }
        let file = if name == "engine" {
            text = patch(
                text,
                "def __getitem__(self, rows: slice)",
                "def __getitem__(self, rows: slice, /)",
            );
            "__init__.pyi".to_string()
        } else {
            let full_prefix = format!("{package}.");
            let submodule = name
                .strip_prefix("engine.")
                .or_else(|| name.strip_prefix(&full_prefix))
                .ok_or_else(|| io::Error::other(format!("unexpected stub module: {name}")))?;
            {
                text = text.replace("import engine\n", &format!("import {package} as engine\n"));
                text = text.replace("from engine import ", &format!("from {package} import "));
                text = text.replace("engine.diffusion", &format!("{package}.diffusion"));
                let relative = submodule.replace('.', "/");
                if matches!(
                    submodule,
                    "diffusion" | "diffusion.minimax_h3" | "diffusion.wan"
                ) {
                    format!("{relative}/__init__.pyi")
                } else {
                    format!("{relative}.pyi")
                }
            }
        };
        if name == "engine.decoder" {
            // The stub writes enums last, but a request's default `keep` names one.
            let start = text
                .find("\n@typing.final\nclass Keep(")
                .ok_or_else(|| io::Error::other("missing Keep enum"))?;
            let enums = text.split_off(start);
            text = patch(
                text,
                "\n@typing.final\nclass Request:",
                &format!("{enums}\n@typing.final\nclass Request:"),
            );
        }
        let path = directory.join(file);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, text)?;
        paths.push(path);
    }
    // Model class declarations come from PyO3 inventory once. Python-only helpers use the
    // small adjacent helper stub, rather than repeating the native classes as aliases.
    for (relative, helpers, exports) in [
        (
            "diffusion/__init__.pyi",
            "\nfrom .contracts import Pipeline as Pipeline\n",
            &["Pipeline"][..],
        ),
        (
            "diffusion/minimax_h3/__init__.pyi",
            concat!(
                "\nfrom .host import host_to_tensor as host_to_tensor\n",
                "from .inputs import prepare_transformer as prepare_transformer\n",
                "from .inputs import transformer_inputs as transformer_inputs\n",
                "from .. import GenerationOutput as GenerationOutput\n",
            ),
            &[
                "GenerationOutput",
                "host_to_tensor",
                "prepare_transformer",
                "transformer_inputs",
            ][..],
        ),
        (
            "diffusion/wan/__init__.pyi",
            concat!(
                "\nfrom .sampling import WanSampling as WanSampling, wan_sampling as wan_sampling\n",
                "from .. import GenerationOutput as GenerationOutput\n",
            ),
            &["GenerationOutput", "WanSampling", "wan_sampling"][..],
        ),
    ] {
        let path = directory.join(relative);
        let mut text = fs::read_to_string(&path)?;
        text = patch(text, "\n__all__ = [", &format!("{helpers}\n__all__ = ["));
        let end = text
            .find("\n]\n")
            .ok_or_else(|| io::Error::other("missing stub exports"))?;
        let added: String = exports
            .iter()
            .map(|name| format!("\n    \"{name}\","))
            .collect();
        text.insert_str(end, &added);
        fs::write(&path, text)?;
    }
    for entry in fs::read_dir(&directory)? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "pyi") && !paths.contains(&path) {
            fs::remove_file(path)?;
        }
    }
    let root = manifest.join("../..");
    for args in [&["format"][..], &["check", "--fix"][..], &["format"][..]] {
        let mut command = match &ruff {
            Some(program) => Command::new(program),
            None => {
                let mut uv = Command::new("uv");
                uv.args(["run", "--only-group", "dev", "ruff"]);
                uv
            }
        };
        let status = command
            .current_dir(&root)
            .args(args)
            .args(&paths)
            .status()?;
        if !status.success() {
            return Err(io::Error::other(format!("ruff {} failed", args[0])).into());
        }
    }
    Ok(())
}
