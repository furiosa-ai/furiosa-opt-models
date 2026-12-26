//! Stage-1 checkpoint parser: host-only path cursor, strict consumed-key tracking, config lookup,
//! tie resolution, and optional delta mode, with no device coupling.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet};
use std::mem;

use furiosa_opt_std::prelude::{M, MaterializableScalar};
use safetensors::tensor::TensorView;

use super::{Checkpoint, LoadError};
use crate::tensor::{Dtype, Source};

/// One host-only traversal of a [`Checkpoint`]: where it is, what it read, which keys are tied,
/// and whether absent leaves resolve to `None` (delta mode).
pub(crate) struct Loader<'a> {
    source: &'a Checkpoint,
    cursor: Cursor,
    ties: Ties,
    read: Vec<String>,
    strict: Option<Strict>,
    optional: bool,
}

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
struct Ties {
    targets: Vec<String>,
    shared: BTreeMap<(String, TypeId), Box<dyn Any>>,
    next_group: u64,
}

impl Ties {
    fn next_group(&mut self) -> u64 {
        let group = self.next_group;
        self.next_group += 1;
        group
    }
}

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
                Loader::under(name, &self.root)
                    && !read.contains(name)
                    && !self.ignore.iter().any(|prefix| Loader::under(name, prefix))
            })
            .collect()
    }
}

impl<'a> Loader<'a> {
    /// A full strict loader at the root of `source`.
    pub(crate) fn new(source: &'a Checkpoint) -> Self {
        Self {
            source,
            cursor: Cursor::default(),
            ties: Ties::default(),
            read: Vec::new(),
            strict: None,
            optional: false,
        }
    }

    /// A partial-delta loader at the root of `source`, where absent leaves resolve to `None`
    /// while unread keys remain strictly rejected.
    pub(crate) fn delta(source: &'a Checkpoint) -> Self {
        Self {
            optional: true,
            ..Self::new(source)
        }
    }

    pub(crate) fn source(&self) -> &'a Checkpoint {
        self.source
    }

    pub(crate) fn is_optional(&self) -> bool {
        self.optional
    }

    /// The checkpoint name of the current position.
    pub(crate) fn name(&self) -> String {
        Self::join(&self.cursor.path)
    }

    /// The tree path of the current position.
    pub(crate) fn path(&self) -> String {
        Self::join(&self.cursor.tree)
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

    /// Whether a rolled layer stack has registered an index slot above the current position.
    pub(crate) fn has_layer_slot(&self) -> bool {
        self.cursor.layer_slot.is_some()
    }

    /// Whether the checkpoint holds any tensor under the current checkpoint name.
    pub(crate) fn has_under(&self) -> bool {
        let prefix = self.name();
        self.source
            .names()
            .iter()
            .any(|name| Self::under(name, &prefix))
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

    /// Enters a rolled layer stack field: leaf stacks inside `visit` insert their layer index right
    /// after this field's segment rather than at the leaf's tail.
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

    /// Runs `visit` with `segment` inserted at the active rolled-layer slot.
    pub(crate) fn at_layer<R>(&mut self, segment: &str, visit: impl FnOnce(&mut Self) -> R) -> R {
        let (tree_pos, path_pos) = self
            .cursor
            .layer_slot
            .take()
            .expect("at_layer requires an active layered scope");
        self.cursor.tree.insert(tree_pos, segment.into());
        self.cursor.path.insert(path_pos, segment.into());
        let result = visit(self);
        self.cursor.path.remove(path_pos);
        self.cursor.tree.remove(tree_pos);
        self.cursor.layer_slot = Some((tree_pos, path_pos));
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

    /// Runs `visit` with `targets` (relative to the current name) recording their [`Source`] leaves
    /// so tied fields read later share the same tie group.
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
            .retain(|(name, _), _| !added.iter().any(|target| Self::under(name, target)));
        result
    }

    /// Refuses a config whose `key` disagrees with `tied`, the tying fixed by the model type.
    pub(crate) fn tying(&mut self, key: &str, tied: bool) -> Result<(), LoadError> {
        let (name, value) = self.config_value(key)?;
        let invalid = |reason: String| LoadError::InvalidData { name, reason };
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

    /// Runs `visit` under strict unused-key accounting when outermost; nested calls just run it.
    pub(crate) fn strict<R>(
        &mut self,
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
        let unexpected = strict.unexpected(self.source, &self.read);
        match unexpected.is_empty() {
            true => Ok(value),
            false => Err(LoadError::Unexpected(unexpected)),
        }
    }

    /// Runs `read` as an optional rule: returns `Ok(None)` when every name it read is absent, and
    /// `Err` on a partial read or any other error.
    pub(crate) fn optional<T>(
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

    /// Marks `name` read so strict accounting accepts it and optional rules track it.
    pub(crate) fn read(&mut self, name: &str) {
        self.read.push(name.into());
    }

    /// The tensor at the current name and that name; recorded as read, `Missing` under it.
    pub(crate) fn tensor(&mut self) -> Result<(String, TensorView<'a>), LoadError> {
        let source = self.source;
        self.find(|name| source.get(name))
    }

    /// The dtype and shape of the tensor at the current name, read without its values.
    pub(crate) fn header(&mut self) -> Result<(String, (Dtype, &'a [usize])), LoadError> {
        let source = self.source;
        self.find(|name| source.header(name))
    }

    /// The values of the float tensor of `shape` at the current name, as FP32.
    pub(crate) fn floats(&mut self, shape: &[usize]) -> Result<Vec<f32>, LoadError> {
        let (name, view) = self.tensor()?;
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

    /// The config value at `key` in the current scope and its config name.
    pub(crate) fn config_value(
        &mut self,
        key: &str,
    ) -> Result<(String, &'a serde_json::Value), LoadError> {
        let path = Self::join(&[Self::join(&self.cursor.scope), key.into()]);
        let name = format!("config.json:{path}");
        self.read(&name);
        let value = path
            .split('.')
            .try_fold(self.source.config(), |value, segment| value.get(segment));
        match value {
            Some(value) => Ok((name, value)),
            None => Err(LoadError::Missing(vec![name])),
        }
    }

    /// The number at `key` in the current scope and its config name.
    pub(crate) fn config_number(&mut self, key: &str) -> Result<(String, f64), LoadError> {
        let (name, value) = self.config_value(key)?;
        match value.as_f64() {
            Some(number) => Ok((name, number)),
            None => Err(LoadError::InvalidData {
                name,
                reason: format!("{value} is not a number"),
            }),
        }
    }

    /// In a tied field, records the target's name and compares any stored copy under the field's
    /// own name, refusing a copy that differs from the target.
    pub(crate) fn compare(&mut self) -> Result<(), LoadError> {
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
        let Some(stored) = self.source.stored(&copy) else {
            return Ok(());
        };
        self.read(&copy);
        let source = self.source;
        let (target_name, target_tensor) = self.find(|n| source.stored(n))?;
        let matches = stored.dtype() == target_tensor.dtype()
            && stored.shape() == target_tensor.shape()
            && match (stored.bytes(), target_tensor.bytes()) {
                (Some(a), Some(b)) => a == b,
                _ => true,
            };
        match matches {
            true => Ok(()),
            false => Err(LoadError::InvalidData {
                name: copy,
                reason: format!("tied copy differs from {target_name}"),
            }),
        }
    }

    /// Builds a [`Source`] leaf through the tie protocol: tied fields of the target's leaf type
    /// reuse the target's [`Source`] and tie group, and tie targets record theirs for later reuse.
    pub(crate) fn leaf_source<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        build: impl FnOnce(&mut Self) -> Result<Source<D, C, S>, LoadError>,
    ) -> Result<Source<D, C, S>, LoadError> {
        self.compare()?;
        self.share_source(build)
    }

    /// Shares a [`Source`] leaf through the tie cache after any stored tied copy was compared.
    fn share_source<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        build: impl FnOnce(&mut Self) -> Result<Source<D, C, S>, LoadError>,
    ) -> Result<Source<D, C, S>, LoadError> {
        let key = (self.name(), TypeId::of::<Source<D, C, S>>());
        if self.cursor.tied.is_some() {
            if let Some(cached) = self.ties.shared.get(&key) {
                let source = cached
                    .downcast_ref::<Source<D, C, S>>()
                    .expect("kept under its type");
                return Ok(source.clone());
            }
            return build(self);
        }
        let source = build(self)?;
        if !self.targets_here() {
            return Ok(source);
        }
        let group = self.ties.next_group();
        let source = source.with_tie(group);
        self.ties.shared.insert(key, Box::new(source.clone()));
        Ok(source)
    }

    fn targets_here(&self) -> bool {
        let name = self.name();
        self.cursor.tied.is_none()
            && self
                .ties
                .targets
                .iter()
                .any(|target| Self::under(&name, target))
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

    fn under(name: &str, prefix: &str) -> bool {
        prefix.is_empty()
            || name
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
    }
}

#[cfg(test)]
mod tests {
    use super::Loader;
    use crate::checkpoint::{Checkpoint, Load, LoadError};
    use crate::tensor::Source;
    use serde_json::json;

    /// Stage-1 header parsing refuses a non-float dtype or a wrong shape without reading values.
    #[test]
    fn rejects_invalid_declared_headers() {
        use furiosa_opt_kernels::ops::attention::full::head::Replicated;
        use furiosa_opt_std::prelude::*;

        axes![Head = 4];
        type Leaf = Source<bf16, m![1], Replicated<Head>>;
        for (dtype, shape, bytes) in [("U8", vec![4], 4), ("BF16", vec![2, 2], 8)] {
            let folder = tempfile::tempdir().unwrap();
            std::fs::write(folder.path().join("config.json"), b"{}").unwrap();
            let header = serde_json::to_vec(&json!({
                "weight": {"dtype": dtype, "shape": shape, "data_offsets": [0, bytes]},
            }))
            .unwrap();
            let length = u64::try_from(header.len()).unwrap().to_le_bytes();
            std::fs::write(
                folder.path().join("model.safetensors"),
                [&length[..], &header].concat(),
            )
            .unwrap();
            let checkpoint = Checkpoint::declared(folder.path()).unwrap();
            let result = Loader::new(&checkpoint)
                .strict(|loader| loader.field("weight", "weight", Leaf::load));
            assert!(matches!(
                result,
                Err(LoadError::InvalidData { name, .. }) if name == "weight"
            ));
        }
    }
}
