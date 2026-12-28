//! Write the engine's type stubs into its Python package.

use pyo3_stub_gen::pyproject::PyProject;
use std::{env, fs, io, path::Path, process::Command};

/// The model roots whose weights `replace` and `overwrite` update.
const ROOTS: [&str; 5] = ["Audio", "CausalLM", "Classifier", "Decoder", "Vision"];

const UPDATES: &str = "dict[str, Tensor[host.Storage]] | dict[str, Tensor[host.Dram]]";

const CHECKPOINT: &str = r#"
@dataclasses.dataclass
class Checkpoint:
    r"""
    The configs and stored tensors of one model or pipeline, as plain data: each JSON document by
    its file's path in the checkpoint, such as `config.json`, and each tensor by name.
    """
    configs: dict[str, typing.Any]
    tensors: dict[str, Tensor[host.Storage]]
    @classmethod
    def open(cls, directory: builtins.str | os.PathLike | pathlib.Path) -> Checkpoint:
        r"""
        The checkpoint of a model's or a pipeline's `directory`: its `checkpoint.configs` and
        `checkpoint.tensors`.

        Raises:
            ValueError: A file is malformed, or two files hold one tensor.
            OSError: The directory or a file cannot be read.
        """
    def read(self) -> Checkpoint:
        r"""
        This checkpoint with every tensor copied into host memory, where neither the page cache's
        eviction nor a later change to its files reaches them.
        """
"#;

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
            text = import_extensions(text);
            let suffix = if class.bases.is_empty() { ":" } else { "(" };
            let anchor = format!("\nclass {}{suffix}", class.name);
            let replacement = format!("\n@typing_extensions.disjoint_base{anchor}");
            text = patch(text, &anchor, &replacement);
        }
        let file = match name.strip_prefix("engine.") {
            None => {
                text = patch(
                    text,
                    "def __getitem__(self, rows: slice) -> Tensor[host.Dram] | Tensor[device.Dram]:",
                    "def __getitem__(self, rows: slice, /) -> Tensor[_M]:",
                );
                text = patch(
                    text,
                    "\n    @staticmethod\n    def empty(shape: list[int], dtype: builtins.str, *, device: Device | None = None) -> Tensor[host.Dram] | Tensor[device.Dram]:\n",
                    "\n    @typing.overload\n    @staticmethod\n    def empty(shape: list[int], dtype: builtins.str, *, device: None = None) -> Tensor[host.Dram]: ...\n    @typing.overload\n    @staticmethod\n    def empty(shape: list[int], dtype: builtins.str, *, device: Device) -> Tensor[device.Dram]:\n",
                );
                text = patch(
                    text,
                    "\n    def to_host(self, device: Device | None = None, out: Tensor[host.Dram] | None = None) -> Tensor[host.Dram] | Submitted:\n",
                    "\n    @typing.overload\n    def to_host(self: Tensor[host.Storage], device: None = None, out: None = None) -> Tensor[host.Dram]: ...\n    @typing.overload\n    def to_host(self: Tensor[device.Dram], device: Device, out: None = None) -> Tensor[host.Dram]: ...\n    @typing.overload\n    def to_host(self: Tensor[device.Dram], device: Device, out: Tensor[host.Dram]) -> Submitted:\n",
                );
                text = patch(
                    text,
                    "\n    def to_device(self, device: Device, out: Tensor[device.Dram] | None = None) -> Tensor[device.Dram] | Submitted:\n",
                    "\n    @typing.overload\n    def to_device(self: Tensor[host.Storage] | Tensor[host.Dram], device: Device, out: None = None) -> Tensor[device.Dram]: ...\n    @typing.overload\n    def to_device(self: Tensor[host.Storage] | Tensor[host.Dram], device: Device, out: Tensor[device.Dram]) -> Submitted:\n",
                );
                for class in ROOTS.iter().chain(&["Adapter", "Diffusion"]) {
                    text = patch(
                        text,
                        &format!(
                            "\n    def to_host(self, device: Device | None = None) -> {class}[host.Dram]:\n"
                        ),
                        &format!(
                            "\n    @typing.overload\n    def to_host(self: {class}[host.Storage], device: None = None) -> {class}[host.Dram]: ...\n    @typing.overload\n    def to_host(self: {class}[device.Dram], device: Device) -> {class}[host.Dram]:\n"
                        ),
                    );
                }
                for class in ROOTS.iter().chain(&["Adapter", "Diffusion"]) {
                    text = narrow(text, class, &["to_device"], &["host.Storage", "host.Dram"]);
                }
                for (methods, memories) in [
                    (&["wait", "done"][..], &["host.Dram", "device.Dram"][..]),
                    (
                        &[
                            "numpy",
                            "write",
                            "read_from_file",
                            "__dlpack__",
                            "__dlpack_device__",
                        ][..],
                        &["host.Dram"][..],
                    ),
                    (&["detach"][..], &["host.Storage"][..]),
                    (&["__getitem__"][..], &["host.Dram", "device.Dram"][..]),
                ] {
                    text = narrow(text, "Tensor", methods, memories);
                }
                for class in ROOTS {
                    text = narrow(text, class, &["forward", "__call__"], &["device.Dram"]);
                    let updated = ["_M", "host.Dram", "device.Dram"];
                    for (method, [any, host, device]) in [
                        (
                            "replace",
                            updated.map(|memory| format!("{class}[{memory}]")),
                        ),
                        ("overwrite", updated.map(|_| "None".to_owned())),
                    ] {
                        text = edit_class(text, class, |body| {
                            patch(
                                body,
                                &format!(
                                    "\n    def {method}(self, *args: typing.Any, **kwargs: typing.Any) -> {any}:\n"
                                ),
                                &format!(
                                    "\n    @typing.overload\n    def {method}(self: {class}[host.Dram], updates: {UPDATES}) -> {host}: ...\n    @typing.overload\n    def {method}(self: {class}[device.Dram], device: Device, updates: {UPDATES}) -> {device}:\n"
                                ),
                            )
                        });
                    }
                }
                // The package defines `Checkpoint` in Python, where no binding describes it.
                text = patch(
                    text,
                    "    \"Classifier\",\n",
                    "    \"Checkpoint\",\n    \"Classifier\",\n",
                );
                text = patch(
                    text,
                    "\nimport typing\n",
                    "\nimport dataclasses\nimport typing\n",
                );
                text = patch(
                    text,
                    "\n@typing.final\nclass Classifier:",
                    &format!("{CHECKPOINT}\n@typing.final\nclass Classifier:"),
                );
                for class in ROOTS.iter().chain(&["Adapter", "Diffusion", "Tensor"]) {
                    text = place_class(text, class);
                }
                text = declare_memory(text, "Adapter", "device.Dram");
                "__init__.pyi".to_string()
            }
            Some(submodule) => {
                text = text.replace("import engine\n", &format!("import {package} as engine\n"));
                text = text.replace("from engine import ", &format!("from {package} import "));
                text = text.replace("from engine.", &format!("from {package}."));
                let file = submodule.replace('.', "/");
                if module.submodules.is_empty() {
                    format!("{file}.pyi")
                } else {
                    format!("{file}/__init__.pyi")
                }
            }
        };
        if name == "engine.decoder" {
            // `pyo3-stub-gen` qualifies `Sequence` as `decoder.Sequence` alongside `typing.Sequence`.
            text = text.replace("decoder.Sequence", "Sequence");
            // A property `cache` hides the submodule from the annotations of its class.
            text = text.replace("[cache.", "[engine.decoder.cache.");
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
        if name == "engine.diffusion" {
            for class in ["AudioVae", "Denoiser", "Text", "VideoVae"] {
                let methods: &[&str] = match class {
                    "Denoiser" => &["forward", "__call__", "forward_cached", "reset_cache"],
                    _ => &["forward", "__call__"],
                };
                text = narrow(text, class, methods, &["engine.device.Dram"]);
                text = place_class(text, class);
            }
            text = declare_memory(text, "AudioVae", "engine.device.Dram");
        }
        let path = directory.join(file);
        fs::create_dir_all(path.parent().expect("a stub lies in the package"))?;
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

/// `text` with its one `anchor` replaced.
fn patch(text: String, anchor: &str, replacement: &str) -> String {
    assert_eq!(text.matches(anchor).count(), 1, "stub anchor: {anchor}");
    text.replacen(anchor, replacement, 1)
}

/// `text` with `edit` applied to `class` alone, from its decorator to the next class.
fn edit_class(text: String, class: &str, edit: impl FnOnce(String) -> String) -> String {
    let header = format!("\n@typing.final\nclass {class}:\n");
    let start = text
        .find(&header)
        .unwrap_or_else(|| panic!("stub class: {class}"));
    let body = start + header.len();
    let end = text[body..]
        .find("\n@typing.final\nclass ")
        .map_or(text.len(), |next| body + next);
    let edited = edit(text[start..end].to_owned());
    [&text[..start], &edited, &text[end..]].concat()
}

/// `text` whose `methods` of `class` take only a `self` in one of `memories`.
fn narrow(text: String, class: &str, methods: &[&str], memories: &[&str]) -> String {
    let owners: Vec<_> = memories
        .iter()
        .map(|memory| format!("{class}[{memory}]"))
        .collect();
    edit_class(text, class, |body| {
        methods.iter().fold(body, |body, method| {
            let anchor = format!("\n    def {method}(self");
            patch(body, &anchor, &format!("{anchor}: {}", owners.join(" | ")))
        })
    })
}

/// `text` with `class` generic over `_M`, the memory its values lie in.
fn place_class(text: String, class: &str) -> String {
    edit_class(text, class, |body| {
        let body = patch(
            body,
            &format!("\nclass {class}:\n"),
            &format!("\nclass {class}(typing.Generic[_M]):\n"),
        );
        let end = "\n    \"\"\"";
        body.replacen(
            end,
            &format!(
                "{end}\n    @classmethod\n    def __class_getitem__(cls, key: typing.Any) -> typing.Any: ..."
            ),
            1,
        )
    })
}

/// `text` with `_M` declared before its first generic class `first`, `default` its default.
fn declare_memory(text: String, first: &str, default: &str) -> String {
    let anchor = format!("\n@typing.final\nclass {first}(");
    let memory = format!("\n_M = typing_extensions.TypeVar(\"_M\", default={default})\n{anchor}");
    patch(import_extensions(text), &anchor, &memory)
}

fn import_extensions(text: String) -> String {
    if text.lines().any(|line| line == "import typing_extensions") {
        return text;
    }
    patch(
        text,
        "\n__all__ = [",
        "\nimport typing_extensions\n\n__all__ = [",
    )
}
