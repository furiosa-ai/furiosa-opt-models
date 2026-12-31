//! The checkpoint parser: host-only path cursor, strict consumed-key tracking, config lookup,
//! tie resolution, and optional delta mode, with no device coupling.

use std::collections::{BTreeMap, BTreeSet};
use std::mem;
use std::sync::Arc;

use furiosa_opt_kernels::tensor::memory::Build;

use super::{Children, Load, View};
use crate::Error;
use crate::tensor::{Dtype, Tensor, TensorView, host};
use std::sync::atomic::{AtomicU64, Ordering};

/// What a parse returns in place of a tensor's values once it checked the header: a read of them
/// that a transfer runs, which owns a handle to the stored bytes and no copy.
pub(crate) struct Reader<T>(Arc<dyn Fn() -> Result<T, Error> + Send + Sync>);

impl<T> Clone for Reader<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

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

/// One host-only traversal of a checkpoint's [`View`]: where it is, what it read, which keys are
/// tied, and whether absent leaves resolve to `None` (delta mode).
pub(crate) struct Loader<'a> {
    source: View<'a>,
    cursor: Cursor,
    ties: Ties,
    read: Vec<String>,
    strict: Option<Strict>,
    optional: bool,
    /// The tree being built: what its children read, and the names some load under.
    children: Children,
    renames: Renames,
    /// The names a model's checkpoint gives the fields of modules several families share.
    family: Renames,
}

/// Fields and the checkpoint names they load under.
type Renames = &'static [(&'static str, &'static str)];

#[derive(Default)]
struct Cursor {
    tree: Vec<String>,
    path: Vec<String>,
    config: Option<String>,
    scope: Vec<String>,
    tied: Option<(String, String)>,
    layer_slot: Option<(usize, usize)>,
}

#[derive(Default)]
pub(super) struct Ties {
    targets: Vec<String>,
    /// The tie of each leaf under a target, by its name.
    shared: BTreeMap<String, u64>,
}

impl Ties {
    /// A tie no other leaf has, for the leaves that share one weight.
    pub(super) fn next() -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }
}

struct Strict {
    root: String,
    start: usize,
    ignore: Vec<String>,
}

impl Strict {
    fn unexpected(self, source: View<'_>, read: &[String]) -> Vec<String> {
        let read: BTreeSet<&str> = read[self.start..].iter().map(String::as_str).collect();
        source
            .names()
            .filter(|name| {
                Loader::under(name, &self.root)
                    && !read.contains(name)
                    && !self.ignore.iter().any(|prefix| Loader::under(name, prefix))
            })
            .map(str::to_owned)
            .collect()
    }
}

impl<'a> Loader<'a> {
    /// A full strict loader at the root of `source`.
    pub(crate) fn new(source: View<'a>) -> Self {
        Self {
            source,
            cursor: Cursor::default(),
            ties: Ties::default(),
            read: Vec::new(),
            strict: None,
            optional: false,
            children: Children::default(),
            renames: &[],
            family: &[],
        }
    }

    /// A partial-delta loader at the root of `source`, where absent leaves hold no layer while
    /// unread keys remain strictly rejected.
    pub(crate) fn delta(source: View<'a>) -> Self {
        Self {
            optional: true,
            ..Self::new(source)
        }
    }

    /// Parses all of the source under the prefix `scope` into `T`, copying no weight bytes and using
    /// no device.
    pub(crate) fn load_at<T: Load>(mut self, scope: &str) -> Result<T, Error> {
        self.field("", scope, |l| l.strict(T::load))
    }

    pub(crate) fn source(&self) -> View<'a> {
        self.source
    }

    pub(crate) fn is_optional(&self) -> bool {
        self.optional
    }

    /// The checkpoint name of the current position.
    pub(crate) fn name(&self) -> String {
        Self::join(&self.cursor.path)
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

    /// Runs `visit` one field down: `tree` and `checkpoint` segments, both restored after it.
    pub(crate) fn field<R>(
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

    /// Runs `visit` at the checkpoint name `name` beside the current one, under the same parent.
    pub(crate) fn beside<R>(&mut self, name: &str, visit: impl FnOnce(&mut Self) -> R) -> R {
        let path = &mut self.cursor.path;
        let last =
            (path.iter().rposition(|segment| !segment.is_empty())).expect("a name to replace");
        let own = mem::replace(&mut path[last], name.into());
        let result = visit(self);
        self.cursor.path[last] = own;
        result
    }

    /// Runs `visit` for a field that may be a stack: its leaves store each layer under this field's
    /// segment and the layer's index, which [`Self::layers`] inserts.
    pub(crate) fn layered<R>(
        &mut self,
        tree: &str,
        checkpoint: &str,
        visit: impl FnOnce(&mut Self) -> R,
    ) -> R {
        assert!(
            self.cursor.layer_slot.is_none(),
            "a layered stack cannot nest inside another layered stack"
        );
        self.cursor.tree.push(tree.into());
        self.cursor.path.push(checkpoint.into());
        self.cursor.layer_slot = Some((self.cursor.tree.len(), self.cursor.path.len()));
        let result = self.below(visit);
        self.cursor.layer_slot = None;
        self.cursor.path.pop();
        self.cursor.tree.pop();
        result
    }

    /// What `read` returns for a leaf, or at each of the `depth` layers of a stack's; `None` for one
    /// an update lacks.
    pub(crate) fn layers<T>(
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
        let mut children = Children::default();
        let layers = (0..depth)
            .map(|index| children.ask(self.at_layer(index, &mut layer)))
            .collect::<Result<Vec<_>, _>>()?;
        children.node(layers.into_iter().collect::<Option<Vec<_>>>())
    }

    /// Runs `visit` with `index` inserted at the stack's segment.
    fn at_layer<R>(&mut self, index: usize, visit: impl FnOnce(&mut Self) -> R) -> R {
        let slot = self.cursor.layer_slot.take();
        let (tree, path) = slot.expect("a stack's leaf lies in a layered field");
        self.cursor.tree.insert(tree, index.to_string());
        self.cursor.path.insert(path, index.to_string());
        let result = visit(self);
        self.cursor.path.remove(path);
        self.cursor.tree.remove(tree);
        self.cursor.layer_slot = slot;
        result
    }

    /// Runs `visit` reading its config under `key`, relative to the current scope.
    pub(crate) fn config<R>(&mut self, key: &str, visit: impl FnOnce(&mut Self) -> R) -> R {
        let entered = match &self.cursor.config {
            Some(outer) => Self::join(&[outer.clone(), key.into()]),
            None => key.into(),
        };
        let previous = self.cursor.config.replace(entered);
        let result = visit(self);
        self.cursor.config = previous;
        result
    }

    /// Runs `visit` reading the checkpoint's document `name` as its config, `Missing` without one.
    pub(crate) fn configured<R>(
        &mut self,
        name: &str,
        visit: impl FnOnce(&mut Self) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let configured = self.source.configured(name)?;
        let previous = mem::replace(&mut self.source, configured);
        let result = visit(self);
        self.source = previous;
        result
    }

    /// Runs `visit` for field `tree` (checkpoint segment `own`) reading the checkpoint at `target`,
    /// a path relative to the declaring struct.
    pub(crate) fn tied<R>(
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
        let layer_slot = self.cursor.layer_slot.take();
        self.cursor.tree.push(tree.into());
        let result = self.below(visit);
        self.cursor.tree.pop();
        self.cursor.layer_slot = layer_slot;
        self.cursor.path = path;
        self.cursor.tied = previous;
        result
    }

    /// Runs `visit` with a [`Self::tie`] for each leaf under `targets` (relative to the current
    /// name), which the fields tied to them share.
    pub(crate) fn ties<R>(&mut self, targets: &[&str], visit: impl FnOnce(&mut Self) -> R) -> R {
        let base = self.name();
        let count = self.ties.targets.len();
        self.ties.targets.extend(
            targets
                .iter()
                .map(|target| Self::join(&[base.clone(), (*target).into()])),
        );
        let result = visit(self);
        let added = self.ties.targets.split_off(count);
        self.ties
            .shared
            .retain(|name, _| !added.iter().any(|target| Self::under(name, target)));
        result
    }

    /// Refuses a config whose `key` disagrees with `tied`, the tying fixed by the model type.
    pub(crate) fn tying(&mut self, key: &str, tied: bool) -> Result<(), Error> {
        let (name, value) = self.config_value(key)?;
        let invalid = |reason: String| Error::InvalidData { name, reason };
        match value.as_bool() {
            Some(actual) if actual == tied => Ok(()),
            Some(actual) => Err(invalid(format!("{actual}, the model type ties: {tied}"))),
            None => Err(invalid(format!("{value} is not a boolean"))),
        }
    }

    /// Declares `prefix` (relative to the current name) known-unused.
    pub(crate) fn ignore(&mut self, prefix: &str) {
        let name = Self::join(&[self.name(), prefix.into()]);
        if let Some(strict) = &mut self.strict {
            strict.ignore.push(name);
        }
    }

    /// The tree `build` makes of its children, each loaded under its field's name.
    pub(crate) fn tree<T>(
        &mut self,
        build: impl FnOnce(&mut Self) -> Option<T>,
    ) -> Result<T, Error> {
        self.rename(&[], build)
    }

    /// [`Self::tree`] whose checkpoint stores each field of `renames` under the name beside it.
    pub(crate) fn rename<T>(
        &mut self,
        renames: Renames,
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
    pub(crate) fn family<R>(&mut self, family: Renames, visit: impl FnOnce(&mut Self) -> R) -> R {
        let outer = mem::replace(&mut self.family, family);
        let result = visit(self);
        self.family = outer;
        result
    }

    /// Runs `visit` under strict unused-key accounting when outermost; nested calls just run it.
    pub(crate) fn strict<R>(
        &mut self,
        visit: impl FnOnce(&mut Self) -> Result<R, Error>,
    ) -> Result<R, Error> {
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
        let unexpected = strict.unexpected(self.source, &self.read);
        match unexpected.is_empty() {
            true => Ok(value),
            false => Err(Error::Unexpected(unexpected)),
        }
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

    /// Marks `name` read so strict accounting accepts it and optional rules track it.
    pub(crate) fn read(&mut self, name: &str) {
        self.read.push(name.into());
    }

    /// The tensor at the current name and that name; recorded as read, `Missing` under it. Only a
    /// scalar's value is read this early: a weight's are left to a [`Reader`].
    pub(crate) fn tensor(&mut self) -> Result<(String, TensorView<'a>), Error> {
        let source = self.source;
        self.find(|name| source.tensor(name))
    }

    /// A handle to `name`, whose header this loader found, for a leaf that reads its values later.
    pub(crate) fn stored(&self, name: &str) -> Tensor<host::Storage> {
        let stored = self.source.stored(name);
        stored.expect("header found this tensor")
    }

    /// The dtype and shape of the tensor at the current name, read without its values.
    pub(crate) fn header(&mut self) -> Result<(String, (Dtype, &'a [usize])), Error> {
        let source = self.source;
        self.find(|name| source.header(name))
    }

    /// The name and dtype of the tensor at the current name, refused unless it is of `shape`.
    pub(crate) fn expect_shape(&mut self, shape: &[usize]) -> Result<(String, Dtype), Error> {
        let (name, (dtype, stored)) = self.header()?;
        match Self::same_shape(stored, shape) {
            Ok(()) => Ok((name, dtype)),
            Err(reason) => Err(Error::InvalidData { name, reason }),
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
        let Some((dtype, shape)) = self.source.header(&name) else {
            return Err(Error::Missing(vec![name]));
        };
        if let Err(reason) = admit(dtype, shape) {
            return Err(Error::InvalidData { name, reason });
        }
        let stored = self.stored(&name);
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

    /// The config value at `key` in the current scope and its config name.
    pub(crate) fn config_value(
        &mut self,
        key: &str,
    ) -> Result<(String, &'a serde_json::Value), Error> {
        let path = Self::join(&[Self::join(&self.cursor.scope), key.into()]);
        let name = format!("{}:{path}", self.source.config_name());
        self.read(&name);
        let value = path
            .split('.')
            .try_fold(self.source.config(), |value, segment| value.get(segment));
        match value {
            Some(value) => Ok((name, value)),
            None => Err(Error::Missing(vec![name])),
        }
    }

    /// The config's `vocab_size`, a token count of at most `capacity`.
    pub(crate) fn vocab_size(&mut self, capacity: usize) -> Result<usize, Error> {
        let (name, tokens) = self.config_value("vocab_size")?;
        tokens
            .as_u64()
            .and_then(|count| usize::try_from(count).ok())
            .filter(|count| (1..=capacity).contains(count))
            .ok_or_else(|| Error::InvalidData {
                name,
                reason: format!("{tokens} is not a token count of at most {capacity}"),
            })
    }

    /// The rows a vocabulary table of `shape` holds, at most `capacity`: the config's `vocab_size`,
    /// or those stored in an update, which has no config.
    pub(crate) fn vocab_rows(&mut self, shape: &[usize], capacity: usize) -> Result<usize, Error> {
        if !self.optional || !self.source.config().is_null() {
            return self.vocab_size(capacity);
        }
        let rows = shape.first().copied();
        rows.filter(|rows| (1..=capacity).contains(rows))
            .ok_or_else(|| Error::InvalidData {
                name: self.name(),
                reason: format!("shape {shape:?} holds no token count of at most {capacity}"),
            })
    }

    /// The number at `key` in the current scope and its config name.
    pub(crate) fn config_number(&mut self, key: &str) -> Result<(String, f64), Error> {
        let (name, value) = self.config_value(key)?;
        match value.as_f64() {
            Some(number) => Ok((name, number)),
            None => Err(Error::InvalidData {
                name,
                reason: format!("{value} is not a number"),
            }),
        }
    }

    /// In a tied field, records the target's name and compares any stored copy under the field's
    /// own name, refusing a copy that differs from the target.
    pub(crate) fn compare(&mut self) -> Result<(), Error> {
        let name = self.name();
        let Some((target, own)) = self
            .cursor
            .tied
            .as_ref()
            .filter(|_| self.cursor.config.is_none())
        else {
            return Ok(());
        };
        let rest = name
            .strip_prefix(target.as_str())
            .expect("a tied field reads below its target");
        let copy = Self::join(&[own.clone(), rest.trim_start_matches('.').into()]);
        self.read(&name);
        let source = self.source;
        let Some(stored) = source.tensor(&copy) else {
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

    /// The tie of the leaf at the current name: a tied field's is its target's, and a leaf no field
    /// may be tied to has none.
    pub(crate) fn tie(&mut self) -> Option<u64> {
        let name = self.name();
        if self.cursor.tied.is_some() {
            return self.ties.shared.get(&name).copied();
        }
        let mut targets = self.ties.targets.iter();
        let target = targets.any(|target| Self::under(&name, target));
        target.then(|| *self.ties.shared.entry(name).or_insert_with(Ties::next))
    }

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

    fn find<T>(&mut self, lookup: impl FnOnce(&str) -> Option<T>) -> Result<(String, T), Error> {
        let name = self.name();
        self.read(&name);
        match lookup(&name) {
            Some(found) => Ok((name, found)),
            None => Err(Error::Missing(vec![name])),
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

    fn under(name: &str, prefix: &str) -> bool {
        prefix.is_empty()
            || name
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
    }
}

impl<T: Load> Build<T> for Loader<'_> {
    fn child(&mut self, name: &'static str) -> Option<T> {
        if self.children.failed.is_some() {
            return None;
        }
        let mut renames = self.family.iter().chain(self.renames);
        let stored = renames
            .find(|(field, _)| *field == name)
            .map_or(name, |(_, stored)| *stored);
        let read = self.field(name, stored, T::load);
        self.children.ask(read).unwrap_or_else(|error| {
            self.children.failed = Some(error);
            None
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Loader;
    use crate::Error;
    use crate::checkpoint::tree::Source;
    use crate::checkpoint::{Load, View};
    use crate::tensor::{Dtype, Tensor, host};
    use furiosa_opt_std::prelude::*;
    use std::collections::BTreeMap;

    axes![Head = 4];
    type Leaf = Source<bf16, m![1], m![Head]>;

    /// A parse refuses a tensor of a non-float dtype or of another shape.
    #[test]
    fn rejects_invalid_headers() -> Result<(), Error> {
        for (dtype, shape) in [(Dtype::U8, vec![4]), (Dtype::Bf16, vec![2, 2])] {
            let bytes = vec![0; 4 * dtype.size()];
            let weight = Tensor::<host::Storage>::from_bytes(bytes, shape, dtype)?;
            let tensors = BTreeMap::from([("weight".to_owned(), weight)]);
            let loaded = Loader::new(View::from_tensors(&tensors))
                .strict(|l| l.field("weight", "weight", Leaf::load));
            assert!(matches!(
                loaded,
                Err(Error::InvalidData { name, .. }) if name == "weight"
            ));
        }
        Ok(())
    }

    /// A vocabulary table of an update, which has no config, holds the rows it stores, at most the
    /// leaf's; one of a whole checkpoint needs the config's count.
    #[test]
    fn counts_the_vocabulary_rows_of_an_update() {
        let tensors = BTreeMap::new();
        let source = View::from_tensors(&tensors);
        let rows = |mut loader: Loader<'_>, rows| loader.vocab_rows(&[rows, Head::SIZE], 8);
        assert_eq!(rows(Loader::delta(source), 6).unwrap(), 6);
        assert!(matches!(
            rows(Loader::delta(source), 9),
            Err(Error::InvalidData { .. })
        ));
        assert!(matches!(
            rows(Loader::new(source), 6),
            Err(Error::Missing(names)) if names == ["config.json:vocab_size"]
        ));
    }
}
