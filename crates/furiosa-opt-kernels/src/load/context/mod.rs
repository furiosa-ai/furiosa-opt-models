//! The position of a traversal, the scopes it is in, and what it read.

use std::collections::{BTreeSet, VecDeque};
use std::mem;

use furiosa_opt_std::prelude::{Device, HbmBuffer, HbmTensor, HostTensor, M, MaterializableScalar};
use safetensors::Dtype;
use safetensors::tensor::TensorView;

use super::{Checkpoint, Children, LoadError};
use stack::Stack;
use ties::Ties;

mod stack;
mod ties;

/// One traversal of a tree: the device its leaves load into, where it is, and what it read.
pub struct Context<'d> {
    device: Option<&'d mut Device>,
    cursor: Cursor,
    ties: Ties,
    /// Every name read, in order: a rule read the names read since it started.
    read: Vec<String>,
    strict: Option<Strict>,
    stack: Option<Stack>,
}

/// Tree path, checkpoint name, and the scopes a traversal is in.
#[derive(Default)]
struct Cursor {
    tree: Vec<String>,
    path: Vec<String>,
    /// The config key entered at the current position: the value a leaf here reads, and the scope
    /// of the fields below it.
    config: Option<String>,
    /// The config keys entered above the current position, outermost first.
    scope: Vec<String>,
    /// The target and own checkpoint prefixes of the tied field being read.
    tied: Option<(String, String)>,
}

/// The outermost checkpoint traversal: it fails with every name below `root` that it neither read
/// (from `start` of the names read) nor ignored.
struct Strict {
    root: String,
    start: usize,
    ignore: Vec<String>,
}

impl Strict {
    fn unexpected(self, source: &Checkpoint, read: &[String]) -> Vec<String> {
        let read: BTreeSet<&String> = read[self.start..].iter().collect();
        source
            .names()
            .into_iter()
            .filter(|name| {
                Context::under(name, &self.root)
                    && !read.contains(name)
                    && !self
                        .ignore
                        .iter()
                        .any(|prefix| Context::under(name, prefix))
            })
            .collect()
    }
}

impl<'d> Context<'d> {
    /// A traversal at the root; leaves load into HBM of `device`, which a borrow does not need.
    pub fn new(device: impl Into<Option<&'d mut Device>>) -> Self {
        Self {
            device: device.into(),
            cursor: Cursor::default(),
            ties: Ties::default(),
            read: Vec::new(),
            strict: None,
            stack: None,
        }
    }

    /// The checkpoint name of the current position.
    pub fn name(&self) -> String {
        Self::join(&self.cursor.path)
    }

    /// The tree path of the current position.
    pub fn path(&self) -> String {
        Self::join(&self.cursor.tree)
    }

    /// The device HBM leaves load into; a traversal that only borrows or builds host leaves has
    /// none.
    pub fn device(&mut self) -> &mut Device {
        (self.device.as_deref_mut()).expect("an HBM leaf loads through a context with a device")
    }

    /// The checkpoint name `name` beside the current name, under the same parent.
    pub(crate) fn sibling(&self, name: &str) -> String {
        match self.name().rsplit_once('.') {
            Some((parent, _)) => format!("{parent}.{name}"),
            None => name.to_string(),
        }
    }

    /// The config key the current leaf reads instead of a tensor.
    pub(crate) fn config_key(&self) -> Option<&str> {
        self.cursor.config.as_deref()
    }

    /// Runs `visit` one field down: `tree` and `checkpoint` segments, both restored after it. A
    /// config key entered above the field scopes the config reads below it.
    pub fn field<R>(
        &mut self,
        tree: &str,
        checkpoint: &str,
        visit: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.cursor.tree.push(tree.into());
        self.cursor.path.push(checkpoint.into());
        let result = self.below(visit);
        self.cursor.path.pop();
        self.cursor.tree.pop();
        result
    }

    /// Runs `visit` reading its config under `key`, relative to the current scope: a leaf reads
    /// the value at `key`, a subtree resolves its config reads there.
    #[doc(hidden)]
    pub fn config<R>(&mut self, key: &str, visit: impl FnOnce(&mut Self) -> R) -> R {
        let entered = match &self.cursor.config {
            Some(outer) => Self::join(&[outer.clone(), key.into()]),
            None => key.into(),
        };
        let previous = self.cursor.config.replace(entered);
        let result = visit(self);
        self.cursor.config = previous;
        result
    }

    /// Runs `visit` for the field `tree` (checkpoint segment `own`) reading the checkpoint at
    /// `target`, a path relative to the declaring struct.
    pub fn tied<R>(
        &mut self,
        tree: &str,
        own: &str,
        target: &str,
        visit: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let base = self.name();
        let at = |relative: &str| Self::join(&[base.clone(), relative.into()]);
        let previous = self.cursor.tied.replace((at(target), at(own)));
        let path = mem::replace(&mut self.cursor.path, vec![at(target)]);
        self.cursor.tree.push(tree.into());
        let result = self.below(visit);
        self.cursor.tree.pop();
        self.cursor.path = path;
        self.cursor.tied = previous;
        result
    }

    /// Declares `prefix` (relative to the current name) known-unused.
    #[doc(hidden)]
    pub fn ignore(&mut self, prefix: &str) {
        let name = Self::join(&[self.name(), prefix.into()]);
        if let Some(strict) = &mut self.strict {
            strict.ignore.push(name);
        }
    }

    /// Every traversal of `source`: the outermost one runs `visit`, then fails with each name below
    /// its root that nothing read or ignored; nested ones only run `visit`.
    pub fn checkpoint<R>(
        &mut self,
        source: &Checkpoint,
        visit: impl FnOnce(&mut Self) -> Result<R, LoadError>,
    ) -> Result<R, LoadError> {
        if self.strict.is_some() {
            return visit(self);
        }
        self.strict = Some(Strict {
            root: self.name(),
            start: self.read.len(),
            ignore: Vec::new(),
        });
        let result = visit(self);
        let strict = self.strict.take().expect("set above");
        let value = result?;
        let unexpected = strict.unexpected(source, &self.read);
        match unexpected.is_empty() {
            true => Ok(value),
            false => Err(LoadError::Unexpected(unexpected)),
        }
    }

    /// Runs `read` as an optional rule: returns `Ok(None)` when every name it read is absent, and
    /// `Err` on a partial read or any other error.
    #[doc(hidden)]
    pub fn optional<T>(
        &mut self,
        read: impl FnOnce(&mut Self) -> Result<T, LoadError>,
    ) -> Result<Option<T>, LoadError> {
        let start = self.read.len();
        match read(self) {
            Ok(value) => Ok(Some(value)),
            Err(LoadError::Missing(absent)) => {
                let required: BTreeSet<&String> = self.read[start..].iter().collect();
                let missed: BTreeSet<&String> = absent.iter().collect();
                if missed == required {
                    Ok(None)
                } else {
                    Err(LoadError::Missing(absent))
                }
            }
            Err(other) => Err(other),
        }
    }

    /// Runs `read` for each of `N` layers under its index, every HBM leaf it uploads filling its
    /// layer of one backing; then `stack`s the layers, whose leaves `Context::stack_layers` takes
    /// back to their backings. Absent names of every layer are reported together.
    #[doc(hidden)]
    pub fn layers<L, R, const N: usize>(
        &mut self,
        mut read: impl FnMut(&mut Self) -> Result<L, LoadError>,
        stack: impl FnOnce([L; N], &mut Self) -> Result<R, LoadError>,
    ) -> Result<R, LoadError> {
        assert!(self.stack.is_none(), "a stack's layer holds no stack");
        self.stack = Some(Stack::fresh(N));
        let mut children = Children::default();
        let built = (0..N)
            .map(|layer| {
                self.stack
                    .as_mut()
                    .expect("fresh stack set above")
                    .set_layer(layer);
                self.cursor.path.push(layer.to_string());
                let loaded = read(self);
                self.cursor.path.pop();
                children.ask(loaded)
            })
            .collect::<Result<Vec<_>, _>>();
        let stacked = built
            .and_then(|built| children.node(built.into_iter().collect::<Option<Vec<L>>>()))
            .and_then(|built| stack(built.try_into().ok().expect("one layer per index"), self));
        self.stack = None;
        stacked
    }

    /// Runs `pack` with `old` backings registered for zero-copy aliasing of untouched HBM leaves
    /// and contiguous reallocation of modified ones.
    pub(crate) fn replace_stack<R>(
        &mut self,
        old: VecDeque<HbmBuffer>,
        pack: impl FnOnce(&mut Self) -> Result<R, LoadError>,
    ) -> Result<R, LoadError> {
        assert!(self.stack.is_none(), "a stack's layer holds no stack");
        self.stack = Some(Stack::replace(old));
        let result = pack(self);
        let stack = self.stack.take().expect("replace stack set above");
        let storage = result?;
        stack.finish_replace();
        Ok(storage)
    }

    /// Marks `name` read: a strict traversal does not report it, and the current rule requires it.
    pub(crate) fn read(&mut self, name: &str) {
        self.read.push(name.into());
    }

    /// The tensor at the current name and that name; recorded as read, `Missing` under it.
    pub fn tensor<'s>(
        &mut self,
        source: &'s Checkpoint,
    ) -> Result<(String, TensorView<'s>), LoadError> {
        self.find(|name| source.get(name))
    }

    /// The dtype and shape of the tensor at the current name, read without its values, and that
    /// name; recorded as read, `Missing` under it.
    pub(crate) fn header<'s>(
        &mut self,
        source: &'s Checkpoint,
    ) -> Result<(String, (Dtype, &'s [usize])), LoadError> {
        self.find(|name| source.header(name))
    }

    /// The values of the float tensor of `shape` at the current name, as FP32.
    pub(crate) fn floats(
        &mut self,
        source: &Checkpoint,
        shape: &[usize],
    ) -> Result<Vec<f32>, LoadError> {
        let (name, view) = self.tensor(source)?;
        let invalid = |reason: String| LoadError::InvalidData {
            name: name.clone(),
            reason,
        };
        if view.shape() != shape {
            let stored = view.shape();
            return Err(invalid(format!(
                "shape {stored:?}, the leaf holds {shape:?}"
            )));
        }
        Checkpoint::floats(&view).ok_or_else(|| {
            let stored = view.dtype();
            invalid(format!("stored as {stored:?}, the leaf holds FP32 values"))
        })
    }

    /// The config value at `key` in the current scope and its config name
    /// (`config.json:text_config.vocab_size`); recorded as read, `Missing` under that name.
    pub(crate) fn config_value<'s>(
        &mut self,
        source: &'s Checkpoint,
        key: &str,
    ) -> Result<(String, &'s serde_json::Value), LoadError> {
        let path = Self::join(&[Self::join(&self.cursor.scope), key.into()]);
        let name = format!("config.json:{path}");
        self.read(&name);
        let value = (path.split('.')).try_fold(source.config(), |value, key| value.get(key));
        match value {
            Some(value) => Ok((name, value)),
            None => Err(LoadError::Missing(vec![name])),
        }
    }

    /// The number at `key` in the current scope and its config name, read as `config_value` reads.
    pub(crate) fn config_number(
        &mut self,
        source: &Checkpoint,
        key: &str,
    ) -> Result<(String, f64), LoadError> {
        let (name, value) = self.config_value(source, key)?;
        match value.as_f64() {
            Some(number) => Ok((name, number)),
            None => Err(LoadError::InvalidData {
                reason: format!("{value} is not a number"),
                name,
            }),
        }
    }

    /// Whether `source` contains any tensor under the current checkpoint name.
    pub(crate) fn has_under(&self, source: &Checkpoint) -> bool {
        let prefix = self.name();
        source.names().iter().any(|name| Self::under(name, &prefix))
    }

    /// `host` in HBM as the leaf at the current position: a new allocation, or in a stack the
    /// current layer of the leaf's backing, which the leaf's first layer allocates.
    pub(crate) fn upload<D: MaterializableScalar, C: M, S: M, E: M>(
        &mut self,
        host: &HostTensor<D, E>,
    ) -> Result<HbmTensor<D, C, S>, LoadError> {
        let path = self.path();
        let device = self
            .device
            .as_deref_mut()
            .expect("an HBM leaf loads through a context with a device");
        Stack::upload(self.stack.as_mut(), device, &path, host)
    }

    /// Packs `N` layer tensors of one HBM leaf into its single contiguous stacked backing.
    pub(crate) fn stack_layers<D: MaterializableScalar, C: M, S: M, const N: usize>(
        &mut self,
        layers: [HbmTensor<D, C, S>; N],
    ) -> Result<HbmBuffer, LoadError> {
        let path = self.path();
        let stack = self.stack.as_mut().expect("a stack packs its layers");
        stack.pack(self.device.as_deref_mut(), &path, layers)
    }

    /// `visit` one level down, its config reads scoped by the key entered at the current position.
    fn below<R>(&mut self, visit: impl FnOnce(&mut Self) -> R) -> R {
        let entered = self.cursor.config.take();
        let scoped = entered.is_some();
        self.cursor.scope.extend(entered);
        let result = visit(self);
        if scoped {
            self.cursor.config = self.cursor.scope.pop();
        }
        result
    }

    /// What `lookup` finds at the current name, and that name; recorded as read, `Missing` under
    /// it.
    fn find<T>(
        &mut self,
        lookup: impl FnOnce(&str) -> Option<T>,
    ) -> Result<(String, T), LoadError> {
        let name = self.name();
        self.read(&name);
        match lookup(&name) {
            Some(found) => Ok((name, found)),
            None => Err(LoadError::Missing(vec![name])),
        }
    }

    fn join(segments: &[String]) -> String {
        segments
            .iter()
            .filter(|segment| !segment.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(".")
    }

    /// Whether `name` is `prefix` or below it.
    fn under(name: &str, prefix: &str) -> bool {
        prefix.is_empty()
            || name
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
    }
}
