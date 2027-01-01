//! The parser of a checkpoint: a host-only walk over its names, and the bytes of the tensors there.
//!
//! - A [`Loader`] is where a walk is, what it read and which leaves are tied. It checks headers and
//!   copies no parameter bytes: it leaves the values to a [`Reader`], which a transfer runs.
//! - A [`TensorView`] is a stored tensor's bytes with their dtype and shape, which a reader converts
//!   and lays out. A checkpoint stores whole axes in the order a leaf's mapping first names them, even
//!   when the device splits them across chips.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::mem;
use std::sync::Arc;

use furiosa_opt_kernels::tensor::memory::Child;
use furiosa_opt_std::prelude::{
    AxisTerm, HostTensor, Index, M, Mapping, MappingExt, MaterializableScalar, ScalarBytes, bf16,
    f8e4m3,
};
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;
use serde_json::Value;

use super::load::quantization::online::Online;
use super::transfer::next_tie;
use super::{Checkpoint, Load, Quantization};
use crate::Error;
use crate::tensor::{Dtype, Tensor, host};

/// Bytes that one task of a parallel conversion writes.
const CHUNK_BYTES: usize = 1 << 20;

/// One host-only traversal of a [`Checkpoint`]: where it is, what it read, which names are tied, and
/// whether absent leaves resolve to `None`, as an update's do.
pub(crate) struct Loader<'a> {
    checkpoint: &'a Checkpoint,
    /// The name of the document it reads as the config.
    document: &'a str,
    /// How it quantizes the projections the checkpoint stores in BF16, if it does.
    quantization: Option<Online>,
    optional: bool,
    path: Vec<String>,
    /// Where in the path the name of a stack's layer goes, in the field of a stack, and that of each
    /// index.
    stack: Option<(usize, fn(usize) -> String)>,
    /// The config key the current leaf reads instead of a tensor, and those of the fields above it.
    config: Option<String>,
    scope: Vec<String>,
    /// The target's name and the own name of the tied field this loader is in.
    tied: Option<(String, String)>,
    /// The names whose leaves other fields may be tied to.
    targets: Vec<String>,
    /// The tie of each leaf under a target, by its name.
    ties: BTreeMap<String, u64>,
    read: Vec<String>,
    /// The prefixes that the running [`Self::strict`] leaves unread; none outside one.
    ignored: Option<Vec<String>>,
    /// The tree being built: what its children read, and the names some load under.
    children: Children,
    renames: Names,
    /// The names a model's checkpoint gives the fields of modules several families share.
    family: Names,
}

/// The names a checkpoint stores fields under, each beside the field's own.
type Names = &'static [(&'static str, &'static str)];

// Where a walk is, and what it accounts for.
impl<'a> Loader<'a> {
    /// A full strict loader at the root of `checkpoint`.
    pub(crate) fn new(checkpoint: &'a Checkpoint) -> Self {
        Self {
            checkpoint,
            document: Checkpoint::CONFIG,
            quantization: None,
            optional: false,
            path: Vec::new(),
            stack: None,
            config: None,
            scope: Vec::new(),
            tied: None,
            targets: Vec::new(),
            ties: BTreeMap::new(),
            read: Vec::new(),
            ignored: None,
            children: Children::default(),
            renames: &[],
            family: &[],
        }
    }

    /// A partial loader at the root of `checkpoint`, an update's: absent leaves hold no layer, while
    /// unread names remain strictly refused.
    pub(crate) fn delta(checkpoint: &'a Checkpoint) -> Self {
        Self {
            optional: true,
            ..Self::new(checkpoint)
        }
    }

    /// This loader, which quantizes BF16 projections as `quantization` says, if at all.
    pub(crate) fn quantizing(self, quantization: Option<Quantization>) -> Result<Self, Error> {
        Ok(Self {
            quantization: Online::of(self.checkpoint, quantization)?,
            ..self
        })
    }

    /// This loader, which reads the document `name` as its config, `Missing` without one.
    pub(crate) fn configured(self, name: &str) -> Result<Self, Error> {
        let (document, _) = (self.checkpoint.configs.get_key_value(name))
            .ok_or_else(|| Error::Missing(vec![name.into()]))?;
        Ok(Self { document, ..self })
    }

    /// Parses all of the checkpoint under the prefix `scope` into `T`, copying no parameter bytes and
    /// using no device.
    pub(crate) fn load_at<T: Load>(mut self, scope: &str) -> Result<T, Error> {
        self.field(scope, |l| l.strict(T::load))
    }

    /// Runs `visit` under strict accounting of unread names when outermost; nested calls just run it.
    pub(crate) fn strict<R>(
        &mut self,
        visit: impl FnOnce(&mut Self) -> Result<R, Error>,
    ) -> Result<R, Error> {
        if self.ignored.is_some() {
            return visit(self);
        }
        let (root, start) = (self.name(), self.read.len());
        self.ignored = Some(Vec::new());
        let result = visit(self);
        let ignored = self.ignored.take().expect("set above");
        let value = result?;
        let read: BTreeSet<&String> = self.read[start..].iter().collect();
        let unexpected: Vec<String> = (self.checkpoint.tensors.keys())
            .filter(|name| {
                Self::under(name, &root)
                    && !read.contains(name)
                    && !ignored.iter().any(|prefix| Self::under(name, prefix))
            })
            .cloned()
            .collect();
        match unexpected.is_empty() {
            true => Ok(value),
            false => Err(Error::Unexpected(unexpected)),
        }
    }

    /// The tree `build` makes of its children, each loaded under its field's name, or under the one
    /// `renames` gives it.
    pub(crate) fn tree<T>(
        &mut self,
        renames: Names,
        build: impl FnOnce(&mut Self) -> Option<T>,
    ) -> Result<T, Error> {
        self.strict(|loader| {
            let parent = mem::take(&mut loader.children);
            let outer = mem::replace(&mut loader.renames, renames);
            let tree = build(loader);
            loader.renames = outer;
            mem::replace(&mut loader.children, parent).node(tree)
        })
    }

    /// Runs `visit` where each field of `family` loads under the name beside it, whatever its module
    /// calls it.
    pub(crate) fn family<R>(&mut self, family: Names, visit: impl FnOnce(&mut Self) -> R) -> R {
        let outer = mem::replace(&mut self.family, family);
        let result = visit(self);
        self.family = outer;
        result
    }

    /// Runs `visit` at `name` below the current one.
    pub(crate) fn field<R>(&mut self, name: &str, visit: impl FnOnce(&mut Self) -> R) -> R {
        self.path.push(name.into());
        let result = self.below(visit);
        self.path.pop();
        result
    }

    /// Runs `visit` at the checkpoint name `name` beside the current one, under the same parent.
    pub(crate) fn beside<R>(&mut self, name: &str, visit: impl FnOnce(&mut Self) -> R) -> R {
        let path = &mut self.path;
        let last =
            (path.iter().rposition(|segment| !segment.is_empty())).expect("a name to replace");
        let own = mem::replace(&mut path[last], name.into());
        let result = visit(self);
        self.path[last] = own;
        result
    }

    /// Runs `visit` for the current field, which may be a stack: its leaves store each layer under
    /// the layer's index below the current name.
    pub(crate) fn stacked<R>(&mut self, visit: impl FnOnce(&mut Self) -> R) -> R {
        self.stacked_at(|index| index.to_string(), visit)
    }

    /// As [`Self::stacked`], for a stack whose layer `index` lies at `name(index)` instead.
    pub(crate) fn stacked_at<R>(
        &mut self,
        name: fn(usize) -> String,
        visit: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let outer = self.stack.replace((self.path.len(), name));
        assert!(outer.is_none(), "a stack cannot nest inside another stack");
        let result = visit(self);
        self.stack = None;
        result
    }

    /// Runs `visit` reading its config under `key`, relative to the current scope.
    pub(crate) fn config<R>(&mut self, key: &str, visit: impl FnOnce(&mut Self) -> R) -> R {
        let entered = match &self.config {
            Some(outer) => Self::join(&[outer.clone(), key.into()]),
            None => key.into(),
        };
        let previous = self.config.replace(entered);
        let result = visit(self);
        self.config = previous;
        result
    }

    /// Runs `visit` with a [`Self::tie`] for each leaf under `targets`, relative to the current name,
    /// which the fields [`Self::tied`] to them share.
    pub(crate) fn share<R>(&mut self, targets: &[&str], visit: impl FnOnce(&mut Self) -> R) -> R {
        let base = self.name();
        let count = self.targets.len();
        self.targets.extend(
            targets
                .iter()
                .map(|target| Self::join(&[base.clone(), (*target).into()])),
        );
        let result = visit(self);
        let added = self.targets.split_off(count);
        self.ties
            .retain(|name, _| !added.iter().any(|target| Self::under(name, target)));
        result
    }

    /// Runs `visit` for the field `own`, which reads the checkpoint at `target` in place of its own
    /// name; both are relative to the current name.
    pub(crate) fn tied<R>(
        &mut self,
        own: &str,
        target: &str,
        visit: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let base = self.name();
        let at = |relative: &str| Self::join(&[base.clone(), relative.into()]);
        let previous = self.tied.replace((at(target), at(own)));
        let path = mem::replace(&mut self.path, vec![at(target)]);
        let stack = self.stack.take();
        let result = self.below(visit);
        self.stack = stack;
        self.path = path;
        self.tied = previous;
        result
    }

    /// Runs `read` as an optional rule: returns `Ok(None)` when every name it read is absent, and
    /// `Err` on a partial read or any other error.
    pub(crate) fn optional<T>(
        &mut self,
        read: impl FnOnce(&mut Self) -> Result<T, Error>,
    ) -> Result<Option<T>, Error> {
        let start = self.read.len();
        match read(self) {
            Ok(value) => Ok(Some(value)),
            Err(Error::Missing(absent)) => {
                let required: BTreeSet<&String> = self.read[start..].iter().collect();
                let missed: BTreeSet<&String> = absent.iter().collect();
                if missed == required {
                    Ok(None)
                } else {
                    Err(Error::Missing(absent))
                }
            }
            Err(other) => Err(other),
        }
    }

    /// Declares `prefix`, relative to the current name, known-unused.
    pub(crate) fn ignore(&mut self, prefix: &str) {
        let name = Self::join(&[self.name(), prefix.into()]);
        if let Some(ignored) = &mut self.ignored {
            ignored.push(name);
        }
    }

    /// Marks `name` read so strict accounting accepts it and optional rules track it.
    pub(crate) fn read(&mut self, name: &str) {
        self.read.push(name.into());
    }

    /// What `read` returns for a leaf, or at each of the `depth` layers of a stack's; `None` for one
    /// an update lacks.
    pub(super) fn layers<T>(
        &mut self,
        depth: Option<usize>,
        mut read: impl FnMut(&mut Self) -> Result<T, Error>,
    ) -> Result<Vec<Option<T>>, Error> {
        let mut layer = |l: &mut Self| match l.optional {
            true => l.optional(&mut read),
            false => read(l).map(Some),
        };
        let Some(depth) = depth else {
            return Ok(vec![layer(self)?]);
        };
        let stack = self.stack.take();
        let (at, name) = stack.expect("a stack's leaf lies in a stacked field");
        let mut children = Children::default();
        let layers = (0..depth)
            .map(|index| {
                self.path.insert(at, name(index));
                let read = layer(self);
                self.path.remove(at);
                children.ask(read)
            })
            .collect::<Result<Vec<_>, _>>();
        self.stack = stack;
        children.node(layers?.into_iter().collect::<Option<Vec<_>>>())
    }

    /// The tie of the leaf at the current name: a tied field's is its target's, and a leaf no field
    /// may be tied to has none.
    pub(super) fn tie(&mut self) -> Option<u64> {
        let name = self.name();
        if self.tied.is_some() {
            return self.ties.get(&name).copied();
        }
        let mut targets = self.targets.iter();
        let target = targets.any(|target| Self::under(&name, target));
        target.then(|| *self.ties.entry(name).or_insert_with(next_tie))
    }

    /// In a tied field, records the target's name and compares any stored copy under the field's
    /// own name, refusing a copy that differs from the target.
    pub(super) fn compare(&mut self) -> Result<(), Error> {
        let name = self.name();
        let Some((target, own)) = self.tied.as_ref().filter(|_| self.config.is_none()) else {
            return Ok(());
        };
        let rest = name
            .strip_prefix(target.as_str())
            .expect("a tied field reads below its target");
        let copy = Self::join(&[own.clone(), rest.trim_start_matches('.').into()]);
        self.read(&name);
        let Some(stored) = self.checkpoint.tensors.get(&copy).map(Tensor::view) else {
            return Ok(());
        };
        self.read(&copy);
        let (target_name, target) = self.tensor()?;
        match stored == target {
            true => Ok(()),
            false => Err(Error::InvalidData {
                name: copy,
                reason: format!("tied copy differs from {target_name}"),
            }),
        }
    }

    pub(crate) fn checkpoint(&self) -> &'a Checkpoint {
        self.checkpoint
    }

    /// The name of the document this loader reads as the config, and its value, null without one.
    pub(crate) fn document(&self) -> (&'a str, &'a Value) {
        let document = self.checkpoint.configs.get(self.document);
        (self.document, document.unwrap_or(&Value::Null))
    }

    pub(crate) fn quantization(&self) -> Option<Online> {
        self.quantization
    }

    pub(crate) fn is_optional(&self) -> bool {
        self.optional
    }

    /// The checkpoint name of the current position.
    pub(crate) fn name(&self) -> String {
        Self::join(&self.path)
    }

    /// The checkpoint name `name` beside the current name, under the same parent.
    pub(crate) fn sibling(&self, name: &str) -> String {
        match self.name().rsplit_once('.') {
            Some((parent, _)) => format!("{parent}.{name}"),
            None => name.to_string(),
        }
    }

    /// Runs `visit` where the config key entered here scopes those below it.
    fn below<R>(&mut self, visit: impl FnOnce(&mut Self) -> R) -> R {
        let entered = self.config.take();
        let scoped = entered.is_some();
        self.scope.extend(entered);
        let result = visit(self);
        if scoped {
            self.config = self.scope.pop();
        }
        result
    }

    fn join(segments: &[String]) -> String {
        segments
            .iter()
            .filter(|segment| !segment.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(".")
    }

    fn under(name: &str, prefix: &str) -> bool {
        prefix.is_empty()
            || name
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
    }
}

// What lies at a name: a tensor or a value of the config.
impl<'a> Loader<'a> {
    /// Checks the header at the current name with `admit` and leaves the values to `read`; both
    /// refuse with the reason alone.
    pub(crate) fn reader<T: 'static>(
        &mut self,
        admit: impl FnOnce(Dtype, &[usize]) -> Result<(), String>,
        read: impl Fn(&TensorView<'_>) -> Result<T, String> + Send + Sync + 'static,
    ) -> Result<Reader<T>, Error> {
        let name = self.name();
        self.reader_of(name, admit, read)
    }

    /// [`Self::reader`] of the tensor `name`, wherever this loader is.
    pub(crate) fn reader_of<T: 'static>(
        &mut self,
        name: String,
        admit: impl FnOnce(Dtype, &[usize]) -> Result<(), String>,
        read: impl Fn(&TensorView<'_>) -> Result<T, String> + Send + Sync + 'static,
    ) -> Result<Reader<T>, Error> {
        self.read(&name);
        let Some(stored) = self.checkpoint.tensors.get(&name).cloned() else {
            return Err(Error::Missing(vec![name]));
        };
        if let Err(reason) = admit(stored.dtype(), stored.shape()) {
            return Err(Error::InvalidData { name, reason });
        }
        Ok(Reader::new(move || {
            read(&stored.view()).map_err(|reason| Error::InvalidData {
                name: name.clone(),
                reason,
            })
        }))
    }

    /// A reader of the float tensor of `shape` at the current name, as FP32.
    pub(crate) fn floats(&mut self, shape: &[usize]) -> Result<Reader<Vec<f32>>, Error> {
        self.reader(
            |dtype, stored| {
                Self::same_shape(stored, shape)?;
                Self::float(dtype)
            },
            |view| Ok(view.floats().expect("a float dtype was admitted")),
        )
    }

    /// The tensor at the current name and that name; recorded as read, `Missing` under it. Only a
    /// scalar's value is read this early: a parameter's are left to a [`Reader`].
    pub(crate) fn tensor(&mut self) -> Result<(String, TensorView<'a>), Error> {
        let tensors = &self.checkpoint.tensors;
        self.find(|name| tensors.get(name).map(Tensor::view))
    }

    /// The dtype and shape of the tensor at the current name, read without its values.
    pub(crate) fn header(&mut self) -> Result<(String, (Dtype, &'a [usize])), Error> {
        let tensors = &self.checkpoint.tensors;
        self.find(|name| {
            let stored = tensors.get(name)?;
            Some((stored.dtype(), stored.shape()))
        })
    }

    /// The name and dtype of the tensor at the current name, refused unless it is of `shape`.
    pub(crate) fn expect_shape(&mut self, shape: &[usize]) -> Result<(String, Dtype), Error> {
        let (name, (dtype, stored)) = self.header()?;
        match Self::same_shape(stored, shape) {
            Ok(()) => Ok((name, dtype)),
            Err(reason) => Err(Error::InvalidData { name, reason }),
        }
    }

    /// A handle to `name`, whose header this loader found, for a leaf that reads its values later.
    pub(crate) fn stored(&self, name: &str) -> Tensor<host::Storage> {
        let stored = self.checkpoint.tensors.get(name);
        stored.expect("header found this tensor").clone()
    }

    /// The config value at `key` in the current scope and its config name.
    pub(crate) fn config_value(&mut self, key: &str) -> Result<(String, &'a Value), Error> {
        let path = Self::join(&[Self::join(&self.scope), key.into()]);
        let (document, config) = self.document();
        let name = format!("{document}:{path}");
        self.read(&name);
        let value = (path.split('.')).try_fold(config, |value, segment| value.get(segment));
        match value {
            Some(value) => Ok((name, value)),
            None => Err(Error::Missing(vec![name])),
        }
    }

    /// The number that the config gives the current leaf and its config name; none for a leaf that a
    /// tensor holds.
    pub(crate) fn config_number(&mut self) -> Result<Option<(String, f64)>, Error> {
        let Some(key) = self.config.clone() else {
            return Ok(None);
        };
        let (name, value) = self.config_value(&key)?;
        match value.as_f64() {
            Some(number) => Ok(Some((name, number))),
            None => Err(Error::InvalidData {
                name,
                reason: format!("{value} is not a number"),
            }),
        }
    }

    /// Refuses a tensor `stored` of another shape than the leaf's.
    pub(crate) fn same_shape(stored: &[usize], shape: &[usize]) -> Result<(), String> {
        match stored == shape {
            true => Ok(()),
            false => Err(format!("shape {stored:?}, the leaf holds {shape:?}")),
        }
    }

    /// Refuses a tensor of a dtype that FP32 does not hold.
    pub(crate) fn float(dtype: Dtype) -> Result<(), String> {
        match dtype.is_float() {
            true => Ok(()),
            false => Err(format!("stored as {dtype}, the leaf holds FP32 values")),
        }
    }

    fn find<T>(&mut self, lookup: impl FnOnce(&str) -> Option<T>) -> Result<(String, T), Error> {
        let name = self.name();
        self.read(&name);
        match lookup(&name) {
            Some(found) => Ok((name, found)),
            None => Err(Error::Missing(vec![name])),
        }
    }
}

impl<T: Load> Child<T> for Loader<'_> {
    fn child(&mut self, name: &'static str) -> Option<T> {
        if self.children.failed.is_some() {
            return None;
        }
        let mut renames = self.family.iter().chain(self.renames);
        let stored = renames
            .find(|(field, _)| *field == name)
            .map_or(name, |(_, stored)| *stored);
        let read = self.field(stored, T::load);
        self.children.ask(read).unwrap_or_else(|error| {
            self.children.failed = Some(error);
            None
        })
    }
}

/// The reads of one node's children, in visit order. A non-`Missing` error ends traversal;
/// otherwise every missing checkpoint name across all children is reported together.
#[derive(Default)]
pub(crate) struct Children {
    missing: Vec<String>,
    /// The error that ended the traversal of a tree its [`Loader`] builds.
    failed: Option<Error>,
}

impl Children {
    /// Records missing names from `read` and returns `Ok(None)`, or propagates any other error.
    pub(crate) fn ask<T>(&mut self, read: Result<T, Error>) -> Result<Option<T>, Error> {
        match read {
            Ok(value) => Ok(Some(value)),
            Err(Error::Missing(names)) => {
                self.missing.extend(names);
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Returns the assembled node or `Missing` containing every absent name recorded.
    pub(crate) fn node<T>(self, node: Option<T>) -> Result<T, Error> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        node.ok_or_else(|| Error::missing(self.missing))
    }
}

/// What a parse returns in place of a tensor's values once it checked the header: a read of them
/// that a transfer runs, which owns a handle to the stored bytes and no copy.
pub(crate) struct Reader<T>(Arc<dyn Fn() -> Result<T, Error> + Send + Sync>);

impl<T> Reader<T> {
    pub(super) fn new(read: impl Fn() -> Result<T, Error> + Send + Sync + 'static) -> Self {
        Self(Arc::new(read))
    }

    pub(super) fn ready(value: T) -> Self
    where
        T: Clone + Send + Sync + 'static,
    {
        Self::new(move || Ok(value.clone()))
    }

    pub(super) fn read(&self) -> Result<T, Error> {
        (self.0)()
    }

    pub(super) fn map<U>(self, change: impl Fn(T) -> U + Send + Sync + 'static) -> Reader<U>
    where
        T: 'static,
    {
        Reader::new(move || self.read().map(&change))
    }
}

impl<T> Clone for Reader<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

/// A stored tensor's values, borrowed with their dtype and shape.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TensorView<'a> {
    dtype: Dtype,
    shape: Vec<usize>,
    data: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// Views little-endian `data`, refused unless it is exactly `shape` elements of `dtype`.
    pub(crate) fn new(dtype: Dtype, shape: Vec<usize>, data: &'a [u8]) -> Result<Self, Error> {
        dtype.check_bytes(&shape, data.len())?;
        Ok(Self { dtype, shape, data })
    }

    pub(crate) fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub(crate) fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub(crate) fn data(&self) -> &'a [u8] {
        self.data
    }
}

impl Tensor<host::Storage> {
    /// The values, borrowed with their dtype and shape.
    pub(crate) fn view(&self) -> TensorView<'_> {
        TensorView {
            dtype: self.dtype(),
            shape: self.shape().to_vec(),
            data: self.bytes(),
        }
    }
}

impl TensorView<'_> {
    /// The values converted to `to` and placed as `layout` orders the stored axes of `element`.
    pub(crate) fn pack(&self, to: Dtype, element: &Mapping, layout: &Mapping) -> HostBuffer {
        let from = self.dtype();
        let src = self.data();
        let width = to.size();
        let stored = Self::stored_axes(element);
        let total = layout.size();
        let image = if total == 0 {
            Vec::new()
        } else {
            let mut image = vec![0; total * width];
            let from_width = from.size();
            let chunk = (CHUNK_BYTES / width).max(1);
            let ordered = Mapping::from_terms(stored.iter().map(|axis| axis.to_term()));
            if layout.normalize() == ordered.normalize() {
                image
                    .par_chunks_mut(chunk * width)
                    .zip(src.par_chunks(chunk * from_width))
                    .for_each(|(dst, src)| from.convert(to, src, dst));
            } else {
                let iter = layout.iter(&stored, &Index::new(), true);
                image
                    .par_chunks_mut(chunk * width)
                    .enumerate()
                    .for_each(|(index, slice)| {
                        let start = index * chunk;
                        let count = slice.len() / width;
                        struct Run {
                            dst: usize,
                            src: usize,
                            len: usize,
                        }
                        let mut run: Option<Run> = None;
                        let flush = |dst: &mut [u8], run: Run| {
                            from.convert(
                                to,
                                &src[run.src * from_width..][..run.len * from_width],
                                &mut dst[run.dst * width..][..run.len * width],
                            );
                        };
                        for (cell, at) in iter.range(start, start + count).enumerate() {
                            if let Some(prev) = &mut run
                                && at == Some(prev.src + prev.len)
                            {
                                prev.len += 1;
                                continue;
                            }
                            if let Some(prev) = run {
                                flush(slice, prev);
                            }
                            run = at.map(|src| Run {
                                dst: cell,
                                src,
                                len: 1,
                            });
                        }
                        if let Some(prev) = run {
                            flush(slice, prev);
                        }
                    });
            }
            image
        };
        HostBuffer::from_vec(image)
    }

    /// The values as FP32, none of a dtype that is no float.
    pub(crate) fn floats(&self) -> Option<Vec<f32>> {
        let data = self.data();
        match self.dtype() {
            Dtype::F32 => Some(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect(),
            ),
            Dtype::Bf16 => Some(
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| half::bf16::from_le_bytes(b).to_f32())
                    .collect(),
            ),
            Dtype::F16 => Some(
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| half::f16::from_le_bytes(b).to_f32())
                    .collect(),
            ),
            _ => None,
        }
    }

    pub(crate) fn bf16(&self, name: &str) -> Result<Cow<'_, [u8]>, Error> {
        Self::admit_bf16(self.dtype(), name)?;
        Ok(match self.dtype() {
            Dtype::F32 => {
                let src = self.data();
                let mut bytes = vec![0; src.len() / Dtype::F32.size() * Dtype::Bf16.size()];
                let chunk = (CHUNK_BYTES / Dtype::Bf16.size()).max(1);
                bytes
                    .par_chunks_mut(chunk * Dtype::Bf16.size())
                    .zip(src.par_chunks(chunk * Dtype::F32.size()))
                    .for_each(|(dst, src)| Dtype::F32.convert(Dtype::Bf16, src, dst));
                Cow::Owned(bytes)
            }
            _ => Cow::Borrowed(self.data()),
        })
    }

    /// The E4M3 codes the bytes are, refused unless each is finite.
    pub(crate) fn codes(&self) -> Result<Vec<f8e4m3>, String> {
        let codes: Vec<f8e4m3> = (self.data().iter())
            .map(|&code| <f8e4m3 as ScalarBytes>::from_le_bytes(&[code]))
            .collect();
        match codes.iter().all(|code| code.to_f32().is_finite()) {
            true => Ok(codes),
            false => Err("weight codes must be finite".into()),
        }
    }

    /// The scales stored in a float dtype, each finite and positive.
    pub(crate) fn scales(&self) -> Result<Vec<f32>, String> {
        let scales = self.floats().expect("a scale dtype was admitted");
        scales.into_iter().map(positive).collect()
    }

    /// The dtype a leaf of `D` holds, refused unless a tensor stored as `from` of `shape` converts to it
    /// and fills the axes of `element`, which `layout` places whole.
    pub(crate) fn admit_layout<D: MaterializableScalar>(
        from: Dtype,
        shape: &[usize],
        name: &str,
        element: &Mapping,
        layout: &Mapping,
    ) -> Result<Dtype, Error> {
        let invalid = |reason: String| Error::InvalidData {
            name: name.into(),
            reason,
        };
        let stored = Self::stored_axes(element);
        let leaf: Vec<usize> = stored.iter().map(|axis| axis.size).collect();
        let one = |shape: &[usize]| shape.len() <= 1 && shape.iter().product::<usize>() == 1;
        let runs = || {
            let mut sizes = leaf.iter();
            shape.iter().all(|&dimension| {
                let mut run = 1;
                while run < dimension {
                    match sizes.next() {
                        Some(size) => run *= size,
                        None => return false,
                    }
                }
                run == dimension
            }) && sizes.next().is_none()
        };
        if !runs() && !(one(shape) && one(&leaf)) {
            return Err(invalid(format!("shape {shape:?}, the leaf holds {leaf:?}")));
        }
        let held = layout.axes();
        let whole = |axis: &AxisTerm| {
            let mut pieces: Vec<_> = held.iter().filter(|h| h.symbol == axis.symbol).collect();
            pieces.sort_by_key(|piece| piece.stride);
            let tiled = pieces.iter().try_fold(1, |covered, piece| {
                (piece.stride == covered).then_some(covered * piece.modulo)
            });
            tiled == Some(axis.size)
        };
        if let Some(axis) = stored.iter().find(|axis| !whole(axis)) {
            return Err(Error::Unsupported {
                name: name.into(),
                reason: format!("the leaf holds part of the axis {}", axis.symbol),
            });
        }
        let to = Dtype::of::<D>().map_err(|error| Error::Unsupported {
            name: name.into(),
            reason: error.to_string(),
        })?;
        match from == to || (from.is_float() && to.is_float()) {
            true => Ok(to),
            false => Err(invalid(format!("stored as {from}, the leaf holds {to}"))),
        }
    }

    /// Validates that `dtype` converts to BF16 as [`Self::bf16`] does: BF16 itself, or FP32.
    pub(crate) fn admit_bf16(dtype: Dtype, name: &str) -> Result<(), Error> {
        match dtype {
            Dtype::Bf16 | Dtype::F32 => Ok(()),
            dtype => Err(Error::InvalidData {
                name: name.into(),
                reason: format!("stored as {dtype}, the leaf holds BF16"),
            }),
        }
    }

    /// The bytes of `host` in the order of `layout`, which names the same axes.
    pub(crate) fn lay_out<D: MaterializableScalar, E: M>(
        host: HostTensor<D, E>,
        layout: &Mapping,
    ) -> HostBuffer {
        let from = E::to_value();
        let normalized = from.normalize();
        if from.size() == layout.size() && normalized == layout.normalize() {
            return host.into_buffer();
        }
        let axes = TensorView::stored_axes(&from);
        let dense = Mapping::from_terms(axes.iter().map(|axis| axis.to_term()));
        // Only a strided or padded source needs a reverse index.
        let cells = (normalized != dense.normalize()).then(|| {
            let mut cells = vec![u32::MAX; dense.size()];
            for (cell, at) in from.iter(&axes, &Index::new(), true).enumerate() {
                if let Some(at) = at {
                    cells[at] = u32::try_from(cell).expect("a layer of fewer than 2^32 cells");
                }
            }
            cells
        });
        let src = host.into_buffer();
        let mut dst = vec![0; D::size_in_bytes_from_length(layout.size())];
        // Chunk boundaries must fall between bytes even for packed 4-bit cells.
        let chunk = D::length_from_bytes(CHUNK_BYTES);
        let iter = layout.iter(&axes, &Index::new(), true);
        dst.par_chunks_mut(CHUNK_BYTES)
            .enumerate()
            .for_each(|(index, slice)| {
                let (start, count) = (index * chunk, D::length_from_bytes(slice.len()));
                for (cell, at) in iter.range(start, start + count).enumerate() {
                    if let Some(at) = at {
                        let at = cells.as_ref().map_or(at, |cells| cells[at] as usize);
                        D::store(slice, cell, D::load(&src, at));
                    }
                }
            });
        HostBuffer::from_vec(dst)
    }

    /// The host tensor whose memory `bytes` are, refused under the leaf's `name`.
    pub(crate) fn typed<D: MaterializableScalar, E: M>(
        bytes: HostBuffer,
        name: &str,
    ) -> Result<HostTensor<D, E>, Error> {
        HostTensor::try_from(bytes).map_err(|error| Error::InvalidData {
            name: name.into(),
            reason: error.to_string(),
        })
    }

    /// The host tensor whose memory `bytes` are, refused with the reason alone.
    pub(crate) fn packed<D: MaterializableScalar, E: M>(
        bytes: Vec<u8>,
    ) -> Result<HostTensor<D, E>, String> {
        HostTensor::try_from(HostBuffer::from_vec(bytes)).map_err(|error| error.to_string())
    }

    /// The axes a checkpoint stores for `element`, outermost first, each whole.
    pub(crate) fn stored_axes(element: &Mapping) -> Vec<AxisTerm> {
        let mut axes: Vec<AxisTerm> = Vec::new();
        let mut pending = vec![element];
        while let Some(mapping) = pending.pop() {
            match mapping {
                Mapping::Symbol { symbol, size }
                    if axes.iter().all(|axis| axis.symbol != *symbol) =>
                {
                    axes.push(AxisTerm {
                        symbol: *symbol,
                        size: *size,
                        stride: 1,
                        modulo: *size,
                    });
                }
                Mapping::Stride { inner, .. }
                | Mapping::Modulo { inner, .. }
                | Mapping::Resize { inner, .. }
                | Mapping::Padding { inner, .. } => pending.push(&**inner),
                Mapping::Pair { left, right } => pending.extend([&**right, &**left]),
                Mapping::Symbol { .. } | Mapping::Broadcast { .. } => {}
            }
        }
        axes
    }
}

/// `scale`, refused unless it is finite and positive.
pub(crate) fn positive(scale: f32) -> Result<f32, String> {
    match scale.is_finite() && scale > 0.0 {
        true => Ok(scale),
        false => Err("scale must be finite and positive".into()),
    }
}

/// The BF16 nearest `value` and the BF16 nearest what that one leaves of it.
pub(crate) fn split(value: f32) -> (bf16, bf16) {
    let high = bf16::from_f32(value);
    (high, bf16::from_f32(value - high.to_f32()))
}

impl Dtype {
    /// Converts the elements of `src`, of this type, one by one into those of `to` in `dst`.
    pub(crate) fn convert(self, to: Self, src: &[u8], dst: &mut [u8]) {
        debug_assert_eq!(dst.len() % to.size(), 0);
        debug_assert_eq!(src.len() % self.size(), 0);
        debug_assert_eq!(dst.len() / to.size(), src.len() / self.size());
        if self == to {
            dst.copy_from_slice(src);
            return;
        }
        match (self, to) {
            (Dtype::F32, Dtype::Bf16) => {
                for (out, &inp) in dst
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<4>().0)
                {
                    *out = half::bf16::from_f32(f32::from_le_bytes(inp)).to_le_bytes();
                }
            }
            (Dtype::F32, Dtype::F16) => {
                for (out, &inp) in dst
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<4>().0)
                {
                    *out = half::f16::from_f32(f32::from_le_bytes(inp)).to_le_bytes();
                }
            }
            (Dtype::Bf16, Dtype::F32) => {
                for (out, &inp) in dst
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<2>().0)
                {
                    *out = half::bf16::from_le_bytes(inp).to_f32().to_le_bytes();
                }
            }
            (Dtype::F16, Dtype::F32) => {
                for (out, &inp) in dst
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<2>().0)
                {
                    *out = half::f16::from_le_bytes(inp).to_f32().to_le_bytes();
                }
            }
            (Dtype::Bf16, Dtype::F16) => {
                for (out, &inp) in dst
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<2>().0)
                {
                    *out =
                        half::f16::from_f32(half::bf16::from_le_bytes(inp).to_f32()).to_le_bytes();
                }
            }
            (Dtype::F16, Dtype::Bf16) => {
                for (out, &inp) in dst
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<2>().0)
                {
                    *out =
                        half::bf16::from_f32(half::f16::from_le_bytes(inp).to_f32()).to_le_bytes();
                }
            }
            _ => unreachable!("`admit` converts only float dtypes"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Loader, TensorView};
    use crate::Error;
    use crate::checkpoint::transfer::Source;
    use crate::checkpoint::{Checkpoint, Load};
    use crate::tensor::{Dtype, Tensor, host};
    use furiosa_opt_std::prelude::*;

    axes![Head = 4, Rows = 8, Columns = 32];
    type Leaf = Source<bf16, m![1], m![Head]>;

    /// A parse refuses a tensor of a non-float dtype or of another shape.
    #[test]
    fn rejects_invalid_headers() -> Result<(), Error> {
        for (dtype, shape) in [(Dtype::U8, vec![4]), (Dtype::Bf16, vec![2, 2])] {
            let bytes = vec![0; 4 * dtype.size()];
            let weight = Tensor::<host::Storage>::from_bytes(bytes, shape, dtype)?;
            let stored = Checkpoint::from_tensors([("weight".to_owned(), weight)].into());
            let loaded = Loader::new(&stored).strict(|l| l.field("weight", Leaf::load));
            assert!(matches!(
                loaded,
                Err(Error::InvalidData { name, .. }) if name == "weight"
            ));
        }
        Ok(())
    }

    /// Packed, padded and strided layers must agree with the host tensor transpose.
    #[test]
    fn matches_transpose() {
        fn check<D: MaterializableScalar, Held: M, Laid: M>(value: impl Fn(usize) -> D) {
            let host = HostTensor::<D, Held>::from_vec((0..Held::SIZE).map(value));
            let transposed = host.clone().into_inner().transpose::<Laid>(true);
            let expected = HostTensor::from(transposed).into_buffer();
            assert_eq!(*TensorView::lay_out(host, &Laid::to_value()), *expected);
        }
        type Table = m![Rows, Columns];
        type Split = m![2, Columns / 16, Rows, Columns % 16];
        type Padded = m![Rows, Columns # 40];
        let bits = |at: usize| bf16::from_bits(at as u16);
        check::<f4e2m1, Table, Split>(|at| f4e2m1::from_bits((at % 13) as u8));
        check::<bf16, Table, Table>(bits);
        check::<bf16, Table, m![Columns, Rows # 16]>(bits);
        check::<bf16, Padded, m![Columns, Rows]>(|at| bits(if at % 40 < 32 { at } else { 0 }));
        check::<i32, m![Rows, Columns / 16], m![Columns / 16, Rows]>(|at| at as i32);
        check::<f32, m![1 # 8], m![4, 1 # 8]>(|at| if at == 0 { 1.0 } else { 0.0 });
    }
}
