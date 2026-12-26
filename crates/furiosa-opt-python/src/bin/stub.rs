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
    let project = PyProject::parse_toml(manifest.join("pyproject.toml"))?;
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
        let file = match name.strip_prefix("engine.") {
            None => {
                text = patch(
                    text,
                    "def __getitem__(self, name: builtins.str)",
                    "def __getitem__(self, name: builtins.str, /)",
                );
                text = patch(
                    text,
                    "def __getitem__(self, rows: slice)",
                    "def __getitem__(self, rows: slice, /)",
                );
                text = patch(
                    text,
                    "\n    def to_host(self, out: HostBuffer | None = None) -> HostBuffer | Submitted:\n",
                    "\n    @typing.overload\n    def to_host(self, out: None = None) -> HostBuffer: ...\n    @typing.overload\n    def to_host(self, out: HostBuffer) -> Submitted:\n",
                );
                text = patch(
                    text,
                    "\n    def to_host(self, out: Tensor[Host] | None = None) -> Tensor[Host] | Submitted:\n",
                    "\n    @typing.overload\n    def to_host(self, out: None = None) -> Tensor[Host]: ...\n    @typing.overload\n    def to_host(self, out: Tensor[Host]) -> Submitted:\n",
                );
                text = patch(
                    text,
                    "\n    def to_hbm(self, device: Device | HbmBuffer | None = None, *, out: HbmBuffer | None = None) -> HbmBuffer | Submitted:\n",
                    "\n    @typing.overload\n    def to_hbm(self, device: Device, *, out: None = None) -> HbmBuffer: ...\n    @typing.overload\n    def to_hbm(self, device: HbmBuffer, *, out: None = None) -> Submitted: ...\n    @typing.overload\n    def to_hbm(self, device: None = None, *, out: HbmBuffer) -> Submitted:\n",
                );
                text = patch(
                    text,
                    "\n    def to_hbm(self, device: Device | Tensor[Hbm] | None = None, *, out: Tensor[Hbm] | None = None) -> Tensor[Hbm] | Submitted:\n",
                    "\n    @typing.overload\n    def to_hbm(self, device: Device, *, out: None = None) -> Tensor[Hbm]: ...\n    @typing.overload\n    def to_hbm(self, device: Tensor[Hbm], *, out: None = None) -> Submitted: ...\n    @typing.overload\n    def to_hbm(self, device: None = None, *, out: Tensor[Hbm]) -> Submitted:\n",
                );
                text = patch(
                    text,
                    "\n@typing.final\nclass Audio:",
                    "\n_M = typing_extensions.TypeVar(\"_M\", default=\"Hbm\")\n\n@typing.final\nclass Audio:",
                );
                for class in [
                    "Audio",
                    "CausalLM",
                    "Classifier",
                    "Decoder",
                    "Diffusion",
                    "Tensor",
                    "Vision",
                ] {
                    let header = format!("\n@typing.final\nclass {class}:\n");
                    let start = text
                        .find(&header)
                        .ok_or_else(|| io::Error::other(format!("missing {class} class")))?;
                    let after = start + header.len();
                    let prop = text[after..]
                        .find("\n    @property\n")
                        .ok_or_else(|| io::Error::other(format!("missing {class} properties")))?;
                    text.insert_str(
                        after + prop,
                        "\n    @classmethod\n    def __class_getitem__(cls, key: typing.Any) -> typing.Any: ...",
                    );
                    text = patch(
                        text,
                        &header,
                        &format!("\n@typing.final\nclass {class}(typing.Generic[_M]):\n"),
                    );
                }
                "__init__.pyi".to_string()
            }
            Some(submodule) => {
                text = text.replace("import engine\n", &format!("import {package} as engine\n"));
                text = text.replace("from engine import ", &format!("from {package} import "));
                if directory.join(submodule).is_dir() {
                    format!("{submodule}/__init__.pyi")
                } else {
                    format!("{submodule}.pyi")
                }
            }
        };
        if name == "engine.decoder" {
            // `pyo3-stub-gen` qualifies `Sequence` as `decoder.Sequence` alongside `typing.Sequence`.
            text = text.replace("decoder.Sequence", "Sequence");
            // The stub writes enums last, but a sequence's default `keep` names one.
            let start = text
                .find("\n@typing.final\nclass Keep(")
                .ok_or_else(|| io::Error::other("missing Keep enum"))?;
            let enums = text.split_off(start);
            text = patch(
                text,
                "\n@typing.final\nclass Sequence:",
                &format!("{enums}\n@typing.final\nclass Sequence:"),
            );
        }
        let path = directory.join(file);
        fs::write(&path, text)?;
        paths.push(path);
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
