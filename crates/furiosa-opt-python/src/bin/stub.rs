//! Write the type stubs of `furiosa_opt_models` into its Python package.
//!
//! - The bindings' metadata takes the types of each memory before it is rendered: overloads,
//!   parameters, return types and generic bases.
//! - The rendered text takes only what the metadata cannot hold: annotations of `self`, decorators,
//!   type variables, the alias `Model`, and the names of modules that a class hides.

use pyo3_stub_gen::TypeInfo;
use pyo3_stub_gen::generate::{
    ClassDef, EnumDef, MemberDef, MethodDef, MethodType, Module, Parameter, ParameterDefault,
    Parameters,
};
use pyo3_stub_gen::pyproject::PyProject;
use pyo3_stub_gen::type_info::ParameterKind;
use std::{env, fs, io, path::Path, process::Command};

/// The model roots whose parameters `replace` and `overwrite` update.
const ROOTS: [&str; 6] = [
    "Audio",
    "CausalLM",
    "Classifier",
    "Decoder",
    "Diffusion",
    "Vision",
];

/// The memory of a device, as a submodule's stub names it.
const PLACED: &str = "furiosa_opt_models.device.Dram";

/// Page-locked host memory, as a submodule's stub names it.
const STAGED: &str = "furiosa_opt_models.host.Dram";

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
    let mut info = furiosa_opt_python::stub_info()?;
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
    for (name, module) in &mut info.modules {
        let enums = std::mem::take(&mut module.enum_);
        (module.class).extend(
            enums
                .into_iter()
                .map(|(id, variants)| (id, native(variants))),
        );
        let submodule = name.strip_prefix(&format!("{package}."));
        let receivers = match submodule {
            None => type_package(module),
            Some("decoder" | "encoder") => vec![type_metadata(module)],
            Some("diffusion") => type_components(module),
            Some(_) => Vec::new(),
        };
        // Attribute docstrings indent their blank lines too, which ruff refuses.
        let mut text: String = module
            .format_with_config(false)
            .lines()
            .flat_map(|line| [line.trim_end(), "\n"])
            .collect();
        for receiver in &receivers {
            text = receiver.annotate(text);
        }
        // Native classes that permit subclasses are disjoint bases for type checkers.
        for class in module.class.values().filter(|class| class.subclass) {
            text = import(text, "typing_extensions");
            let suffix = if class.bases.is_empty() { ":" } else { "(" };
            let anchor = format!("\nclass {}{suffix}", class.name);
            let replacement = format!("\n@typing_extensions.disjoint_base{anchor}");
            text = patch(text, &anchor, &replacement);
        }
        let file = match submodule {
            None => {
                text = import(text, "dataclasses");
                text = import(text, "os");
                let roots = ROOTS.map(|root| format!("{root}[_M]")).join(" | ");
                let anchor = "\n@typing.final\nclass Adapter(";
                let checkpoint = "\n@dataclasses.dataclass\nclass Checkpoint:\n    configs: builtins.dict[builtins.str, typing.Any]\n    tensors: builtins.dict[builtins.str, Tensor[host.Storage]]\n    @classmethod\n    def open(cls, directory: builtins.str | os.PathLike[builtins.str]) -> Checkpoint: ...\n    def read(self) -> Checkpoint: ...\n";
                let model = format!("\nModel: typing.TypeAlias = {roots}\n{checkpoint}{anchor}");
                text = patch(text, anchor, &model);
                text = declare_memory(text, "\nModel: ", "device.Dram");
                "__init__.pyi".to_string()
            }
            Some(submodule) => {
                let file = submodule.replace('.', "/");
                if module.submodules.is_empty() {
                    format!("{file}.pyi")
                } else {
                    format!("{file}/__init__.pyi")
                }
            }
        };
        if submodule == Some("decoder") {
            // `pyo3-stub-gen` qualifies `Sequence` as `decoder.Sequence` alongside `typing.Sequence`.
            text = text.replace("decoder.Sequence", "Sequence");
            // A property `cache` hides the submodule from the annotations of its class.
            text = text.replace("[cache.", "[furiosa_opt_models.decoder.cache.");
        }
        let generic = match submodule {
            Some("decoder" | "encoder") => Some("Metadata"),
            Some("diffusion") => Some("Denoiser"),
            _ => None,
        };
        if let Some(first) = generic {
            text = declare_memory(text, &format!("\n@typing.final\nclass {first}("), PLACED);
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

/// The types of `self` in a method, one for each of its overloads.
struct Receivers {
    class: &'static str,
    method: &'static str,
    owners: Vec<String>,
}

impl Receivers {
    /// `self` of `class` lies in one of the memories each of `overloads` lists.
    fn new(class: &'static str, method: &'static str, overloads: &[&[&str]]) -> Self {
        let owner = |memories: &&[&str]| {
            let owners = memories.iter().map(|memory| format!("{class}[{memory}]"));
            owners.collect::<Vec<_>>().join(" | ")
        };
        Self {
            class,
            method,
            owners: overloads.iter().map(owner).collect(),
        }
    }

    /// `text` with `self` of the method annotated.
    fn annotate(&self, mut text: String) -> String {
        let Self {
            class,
            method,
            owners,
        } = self;
        let start = text
            .find(&format!("\nclass {class}("))
            .unwrap_or_else(|| panic!("stub class: {class}"));
        let mut rest = text.split_off(start);
        let anchor = format!("\n    def {method}(self");
        for owner in owners {
            let at = rest
                .find(&anchor)
                .filter(|&at| !rest[1..at].contains("\nclass "))
                .unwrap_or_else(|| panic!("stub method: {class}.{method}"));
            let tail = rest.split_off(at + anchor.len());
            text.extend([rest.as_str(), ": ", owner]);
            rest = tail;
        }
        text + &rest
    }
}

/// Types the classes of the package by the memory their values lie in.
fn type_package(module: &mut Module) -> Vec<Receivers> {
    const STORAGE: &str = "host.Storage";
    const HOST: &str = "host.Dram";
    const DEVICE: &str = "device.Dram";
    // The package defines these two in Python, where no binding describes them.
    module.verbatim_all_entries.insert("Checkpoint".to_owned());
    module.verbatim_all_entries.insert("Model".to_owned());
    let mut receivers = Vec::new();

    let tensor = class(module, "Tensor");
    parametrize(tensor);
    let getitem = method(tensor, "__getitem__");
    getitem.r#return = TypeInfo::unqualified("Tensor[_M]");
    let Parameters {
        positional_only,
        positional_or_keyword,
        ..
    } = &mut getitem.parameters;
    positional_only.append(positional_or_keyword);
    let empty = method(tensor, "empty").clone();
    let forms = [
        specialize(&empty, &[("device", "None")], "Tensor[host.Dram]"),
        specialize(&empty, &[("device", "Device")], "Tensor[device.Dram]"),
    ];
    overload(tensor, forms);
    let to_host = method(tensor, "to_host").clone();
    let forms = [
        (&[("device", "None"), ("out", "None")], "Tensor[host.Dram]"),
        (
            &[("device", "Device"), ("out", "None")],
            "Tensor[host.Dram]",
        ),
        (
            &[("device", "Device"), ("out", "Tensor[host.Dram]")],
            "Submitted",
        ),
    ]
    .map(|(parameters, output)| specialize(&to_host, parameters, output));
    overload(tensor, forms);
    let to_device = method(tensor, "to_device").clone();
    let forms = [
        specialize(&to_device, &[("out", "None")], "Tensor[device.Dram]"),
        specialize(&to_device, &[("out", "Tensor[device.Dram]")], "Submitted"),
    ];
    overload(tensor, forms);
    for (method, overloads) in [
        ("mapping", &[&[DEVICE][..]][..]),
        ("is_pinned", &[&[HOST]]),
        ("detach", &[&[STORAGE]]),
        ("read_from_file", &[&[HOST]]),
        ("write_to_file", &[&[HOST]]),
        ("numpy", &[&[HOST]]),
        ("__dlpack__", &[&[HOST]]),
        ("__dlpack_device__", &[&[HOST]]),
        ("wait", &[&[HOST, DEVICE]]),
        ("done", &[&[HOST, DEVICE]]),
        ("__getitem__", &[&[HOST, DEVICE]]),
        ("to_host", &[&[STORAGE], &[DEVICE], &[DEVICE]]),
        ("to_device", &[&[STORAGE, HOST], &[STORAGE, HOST]]),
    ] {
        receivers.push(Receivers::new("Tensor", method, overloads));
    }

    for name in ROOTS.into_iter().chain(["Adapter"]) {
        let root = class(module, name);
        parametrize(root);
        let to_host = method(root, "to_host").clone();
        let staged = format!("{name}[{HOST}]");
        let forms =
            ["None", "Device"].map(|device| specialize(&to_host, &[("device", device)], &staged));
        overload(root, forms);
        let placed = format!("{name}[{DEVICE}]");
        method(root, "to_device").r#return = TypeInfo::unqualified(&placed);
        receivers.push(Receivers::new(name, "to_host", &[&[STORAGE], &[DEVICE]]));
        receivers.push(Receivers::new(name, "to_device", &[&[STORAGE, HOST]]));
    }
    for name in ROOTS {
        let root = class(module, name);
        let stored = format!("{name}[{STORAGE}]");
        method(root, "__new__").r#return = TypeInfo::unqualified(&stored);
        for update in ["replace", "overwrite"] {
            let bound = method(root, update).clone();
            let forms = [("None", HOST), ("Device", DEVICE)].map(|(device, memory)| {
                let output = match update {
                    "replace" => format!("{name}[{memory}]"),
                    _ => "None".to_owned(),
                };
                specialize(&bound, &[("device", device)], &output)
            });
            overload(root, forms);
            receivers.push(Receivers::new(name, update, &[&[HOST], &[DEVICE]]));
        }
        if name != "Diffusion" {
            for call in ["forward", "__call__"] {
                receivers.push(Receivers::new(name, call, &[&[DEVICE]]));
            }
        }
        // A vision encoder packs a call in any memory, and an audio encoder packs none.
        if !["Audio", "Vision"].contains(&name) {
            receivers.push(Receivers::new(name, "metadata", &[&[DEVICE]]));
        }
    }
    receivers
}

/// Types the metadata of a submodule's calls by the memory it lies in.
fn type_metadata(module: &mut Module) -> Receivers {
    let metadata = class(module, "Metadata");
    parametrize(metadata);
    let to_device = method(metadata, "to_device").clone();
    let (placed, copied) = (
        format!("Metadata[{PLACED}]"),
        "furiosa_opt_models.Submitted",
    );
    let forms = [
        specialize(&to_device, &[("out", "None")], &placed),
        specialize(&to_device, &[("out", &placed)], copied),
    ];
    overload(metadata, forms);
    method(metadata, "empty").r#return = TypeInfo::unqualified(&placed);
    Receivers::new("Metadata", "to_device", &[&[STAGED], &[STAGED]])
}

/// Types the components and the metadata of a diffusion pipeline by the memory they lie in.
fn type_components(module: &mut Module) -> Vec<Receivers> {
    parametrize(class(module, "Metadata"));
    let mut receivers = vec![
        Receivers::new("Metadata", "to_device", &[&[STAGED]]),
        Receivers::new("Denoiser", "metadata", &[&[PLACED]]),
    ];
    for name in ["Denoiser", "Embedder", "Head", "Layer", "Text", "Vae"] {
        parametrize(class(module, name));
        for method in ["forward", "__call__"] {
            receivers.push(Receivers::new(name, method, &[&[PLACED]]));
        }
    }
    receivers
}

/// The class a native enum is at run time: no `enum.Enum`, its variants attributes of its own type.
fn native(variants: EnumDef) -> ClassDef {
    let member = |&(name, doc): &(&'static str, &'static str)| MemberDef {
        name,
        r#type: TypeInfo::unqualified(&format!("typing.ClassVar[{}]", variants.name)),
        doc,
        default: None,
        deprecated: None,
    };
    ClassDef {
        name: variants.name,
        module: variants.module,
        doc: variants.doc,
        attrs: variants.variants.iter().map(member).collect(),
        getter_setters: Default::default(),
        methods: Default::default(),
        bases: Vec::new(),
        classes: Vec::new(),
        match_args: None,
        subclass: false,
    }
}

fn class<'a>(module: &'a mut Module, name: &str) -> &'a mut ClassDef {
    (module.class.values_mut())
        .find(|class| class.name == name)
        .unwrap_or_else(|| panic!("stub class: {name}"))
}

/// The one definition of the method `name`.
fn method<'a>(class: &'a mut ClassDef, name: &str) -> &'a mut MethodDef {
    match class.methods.get_mut(name).map(Vec::as_mut_slice) {
        Some([method]) => method,
        _ => panic!("stub method: {}.{name}", class.name),
    }
}

fn parameter(name: &'static str, annotation: &str) -> Parameter {
    Parameter {
        name,
        kind: ParameterKind::PositionalOrKeyword,
        type_info: TypeInfo::unqualified(annotation),
        default: ParameterDefault::None,
    }
}

/// Makes `class` generic over `_M`, the memory its values lie in.
fn parametrize(class: &mut ClassDef) {
    let mut generic = TypeInfo::with_module("typing.Generic[_M]", "typing".into());
    // `_M` is a type variable of `typing_extensions`.
    generic.import.insert("typing_extensions".into());
    class.bases.push(generic);
    let getitem = MethodDef {
        name: "__class_getitem__",
        parameters: Parameters {
            positional_or_keyword: vec![parameter("key", "typing.Any")],
            ..Parameters::new()
        },
        r#return: TypeInfo::any(),
        doc: "",
        r#type: MethodType::Class,
        is_async: false,
        deprecated: None,
        type_ignored: None,
        is_overload: false,
    };
    (class.methods).shift_insert(0, getitem.name.to_owned(), vec![getitem]);
}

/// `method` with these types of its `parameters` and of its return; a parameter of another type
/// than `None` loses its default.
fn specialize(method: &MethodDef, parameters: &[(&str, &str)], output: &str) -> MethodDef {
    let mut form = method.clone();
    form.r#return = TypeInfo::unqualified(output);
    for &(name, annotation) in parameters {
        let Parameters {
            positional_or_keyword,
            keyword_only,
            ..
        } = &mut form.parameters;
        let parameter = (positional_or_keyword.iter_mut().chain(keyword_only))
            .find(|parameter| parameter.name == name)
            .unwrap_or_else(|| panic!("stub parameter: {}({name})", method.name));
        parameter.type_info = TypeInfo::unqualified(annotation);
        if annotation != "None" {
            parameter.default = ParameterDefault::None;
        }
    }
    form
}

/// Declares `forms` as the overloads of their method in `class`; the last one keeps its docs.
fn overload<const N: usize>(class: &mut ClassDef, mut forms: [MethodDef; N]) {
    for form in &mut forms {
        form.is_overload = true;
    }
    for form in &mut forms[..N - 1] {
        form.doc = "";
    }
    class.methods.insert(forms[0].name.to_owned(), forms.into());
}

/// `text` with its one `anchor` replaced.
fn patch(text: String, anchor: &str, replacement: &str) -> String {
    assert_eq!(text.matches(anchor).count(), 1, "stub anchor: {anchor}");
    text.replacen(anchor, replacement, 1)
}

/// `text` with `_M` declared before `anchor`, its first use, and `default` its default.
fn declare_memory(text: String, anchor: &str, default: &str) -> String {
    let memory = format!("\n_M = typing_extensions.TypeVar(\"_M\", default={default})\n{anchor}");
    patch(text, anchor, &memory)
}

/// `text` importing `module`, which `ruff` sorts among its other imports.
fn import(text: String, module: &str) -> String {
    let import = format!("import {module}");
    if text.lines().any(|line| line == import) {
        return text;
    }
    let anchor = "\n__all__ = [";
    patch(text, anchor, &format!("\n{import}\n{anchor}"))
}
