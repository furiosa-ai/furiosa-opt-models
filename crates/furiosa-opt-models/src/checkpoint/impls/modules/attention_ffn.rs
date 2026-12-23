//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for attention and
//! feed-forward module structs.

use furiosa_opt_kernels::modules::attention::{
    Attention, Full, KeyValue, NormalizedQkv, Positioned, Projection, Unprojected,
};
use furiosa_opt_kernels::modules::feedforward::glu::Glu;
use furiosa_opt_kernels::modules::feedforward::{ExpertMlp, Mlp, Moe, Routed};
use furiosa_opt_kernels::tensor::memory::Memory;

use crate::checkpoint::{
    Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer, ZipOp,
};

// Attention

impl<Qkv: Footprint, Cache: Footprint, Attend: Footprint, Project: Footprint> Footprint
    for Attention<Qkv, Cache, Attend, Project>
{
    const SIZE: usize = Qkv::SIZE + Cache::SIZE + Attend::SIZE + Project::SIZE;
}

impl<Qkv: Load, Cache: Load, Attend: Load, Project: Load> Load
    for Attention<Qkv, Cache, Attend, Project>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let qkv = children.ask(l.field("qkv", "", Qkv::load))?;
            let cache = children.ask(l.field("cache", "", Cache::load))?;
            let attend = children.ask(l.field("attend", "", Attend::load))?;
            let output = children.ask(l.field("output", "", Project::load))?;
            let node = match (qkv, cache, attend, output) {
                (Some(qkv), Some(cache), Some(attend), Some(output)) => Some(Self {
                    qkv,
                    cache,
                    attend,
                    output,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Qkv: Transfer, Cache: Transfer, Attend: Transfer, Project: Transfer> Transfer
    for Attention<Qkv, Cache, Attend, Project>
{
    type In<X: Memory> = Attention<Qkv::In<X>, Cache::In<X>, Attend::In<X>, Project::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let qkv = path.push("qkv", |p| Qkv::map::<From, To, O>(&from.qkv, op, p))?;
        let cache = path.push("cache", |p| Cache::map::<From, To, O>(&from.cache, op, p))?;
        let attend = path.push("attend", |p| {
            Attend::map::<From, To, O>(&from.attend, op, p)
        })?;
        let output = path.push("output", |p| {
            Project::map::<From, To, O>(&from.output, op, p)
        })?;
        Ok(Attention {
            qkv,
            cache,
            attend,
            output,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let qkv = path.push("qkv", |p| {
            Qkv::zip::<Base, Patch, Out, O>(&base.qkv, &patch.qkv, op, p)
        })?;
        let cache = path.push("cache", |p| {
            Cache::zip::<Base, Patch, Out, O>(&base.cache, &patch.cache, op, p)
        })?;
        let attend = path.push("attend", |p| {
            Attend::zip::<Base, Patch, Out, O>(&base.attend, &patch.attend, op, p)
        })?;
        let output = path.push("output", |p| {
            Project::zip::<Base, Patch, Out, O>(&base.output, &patch.output, op, p)
        })?;
        Ok(Attention {
            qkv,
            cache,
            attend,
            output,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("qkv", |p| {
            Qkv::overwrite::<Target, Patch, O>(&mut target.qkv, &patch.qkv, op, p)
        })?;
        path.push("cache", |p| {
            Cache::overwrite::<Target, Patch, O>(&mut target.cache, &patch.cache, op, p)
        })?;
        path.push("attend", |p| {
            Attend::overwrite::<Target, Patch, O>(&mut target.attend, &patch.attend, op, p)
        })?;
        path.push("output", |p| {
            Project::overwrite::<Target, Patch, O>(&mut target.output, &patch.output, op, p)
        })
    }
}

// Positioned

impl<Proj: Footprint, Position: Footprint> Footprint for Positioned<Proj, Position> {
    const SIZE: usize = Proj::SIZE + Position::SIZE;
}

impl<Proj: Load, Position: Load> Load for Positioned<Proj, Position> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let projection = children.ask(l.field("projection", "", Proj::load))?;
            let positions = children.ask(l.field("positions", "", Position::load))?;
            children
                .node(projection.zip(positions))
                .map(|(projection, positions)| Self {
                    projection,
                    positions,
                })
        })
    }
}

impl<Proj: Transfer, Position: Transfer> Transfer for Positioned<Proj, Position> {
    type In<X: Memory> = Positioned<Proj::In<X>, Position::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let projection = path.push("projection", |p| {
            Proj::map::<From, To, O>(&from.projection, op, p)
        })?;
        let positions = path.push("positions", |p| {
            Position::map::<From, To, O>(&from.positions, op, p)
        })?;
        Ok(Positioned {
            projection,
            positions,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let projection = path.push("projection", |p| {
            Proj::zip::<Base, Patch, Out, O>(&base.projection, &patch.projection, op, p)
        })?;
        let positions = path.push("positions", |p| {
            Position::zip::<Base, Patch, Out, O>(&base.positions, &patch.positions, op, p)
        })?;
        Ok(Positioned {
            projection,
            positions,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("projection", |p| {
            Proj::overwrite::<Target, Patch, O>(&mut target.projection, &patch.projection, op, p)
        })?;
        path.push("positions", |p| {
            Position::overwrite::<Target, Patch, O>(&mut target.positions, &patch.positions, op, p)
        })
    }
}

// NormalizedQkv

impl<Proj: Footprint, QueryNorm: Footprint, KeyNorm: Footprint> Footprint
    for NormalizedQkv<Proj, QueryNorm, KeyNorm>
{
    const SIZE: usize = Proj::SIZE + QueryNorm::SIZE + KeyNorm::SIZE;
}

impl<Proj: Load, QueryNorm: Load, KeyNorm: Load> Load for NormalizedQkv<Proj, QueryNorm, KeyNorm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let projection = children.ask(l.field("projection", "", Proj::load))?;
            let query_norm = children.ask(l.field("query_norm", "", QueryNorm::load))?;
            let key_norm = children.ask(l.field("key_norm", "", KeyNorm::load))?;
            let node = match (projection, query_norm, key_norm) {
                (Some(projection), Some(query_norm), Some(key_norm)) => Some(Self {
                    projection,
                    query_norm,
                    key_norm,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Proj: Transfer, QueryNorm: Transfer, KeyNorm: Transfer> Transfer
    for NormalizedQkv<Proj, QueryNorm, KeyNorm>
{
    type In<X: Memory> = NormalizedQkv<Proj::In<X>, QueryNorm::In<X>, KeyNorm::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let projection = path.push("projection", |p| {
            Proj::map::<From, To, O>(&from.projection, op, p)
        })?;
        let query_norm = path.push("query_norm", |p| {
            QueryNorm::map::<From, To, O>(&from.query_norm, op, p)
        })?;
        let key_norm = path.push("key_norm", |p| {
            KeyNorm::map::<From, To, O>(&from.key_norm, op, p)
        })?;
        Ok(NormalizedQkv {
            projection,
            query_norm,
            key_norm,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let projection = path.push("projection", |p| {
            Proj::zip::<Base, Patch, Out, O>(&base.projection, &patch.projection, op, p)
        })?;
        let query_norm = path.push("query_norm", |p| {
            QueryNorm::zip::<Base, Patch, Out, O>(&base.query_norm, &patch.query_norm, op, p)
        })?;
        let key_norm = path.push("key_norm", |p| {
            KeyNorm::zip::<Base, Patch, Out, O>(&base.key_norm, &patch.key_norm, op, p)
        })?;
        Ok(NormalizedQkv {
            projection,
            query_norm,
            key_norm,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("projection", |p| {
            Proj::overwrite::<Target, Patch, O>(&mut target.projection, &patch.projection, op, p)
        })?;
        path.push("query_norm", |p| {
            QueryNorm::overwrite::<Target, Patch, O>(
                &mut target.query_norm,
                &patch.query_norm,
                op,
                p,
            )
        })?;
        path.push("key_norm", |p| {
            KeyNorm::overwrite::<Target, Patch, O>(&mut target.key_norm, &patch.key_norm, op, p)
        })
    }
}

// Projection

impl<Query: Footprint, Key: Footprint, Value: Footprint> Footprint
    for Projection<Query, Key, Value>
{
    const SIZE: usize = Query::SIZE + Key::SIZE + Value::SIZE;
}

impl<Query: Load, Key: Load, Value: Load> Load for Projection<Query, Key, Value> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let query = children.ask(l.field("query", "", Query::load))?;
            let key = children.ask(l.field("key", "", Key::load))?;
            let value = children.ask(l.field("value", "", Value::load))?;
            let node = match (query, key, value) {
                (Some(query), Some(key), Some(value)) => Some(Self { query, key, value }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Query: Transfer, Key: Transfer, Value: Transfer> Transfer for Projection<Query, Key, Value> {
    type In<X: Memory> = Projection<Query::In<X>, Key::In<X>, Value::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let query = path.push("query", |p| Query::map::<From, To, O>(&from.query, op, p))?;
        let key = path.push("key", |p| Key::map::<From, To, O>(&from.key, op, p))?;
        let value = path.push("value", |p| Value::map::<From, To, O>(&from.value, op, p))?;
        Ok(Projection { query, key, value })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let query = path.push("query", |p| {
            Query::zip::<Base, Patch, Out, O>(&base.query, &patch.query, op, p)
        })?;
        let key = path.push("key", |p| {
            Key::zip::<Base, Patch, Out, O>(&base.key, &patch.key, op, p)
        })?;
        let value = path.push("value", |p| {
            Value::zip::<Base, Patch, Out, O>(&base.value, &patch.value, op, p)
        })?;
        Ok(Projection { query, key, value })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("query", |p| {
            Query::overwrite::<Target, Patch, O>(&mut target.query, &patch.query, op, p)
        })?;
        path.push("key", |p| {
            Key::overwrite::<Target, Patch, O>(&mut target.key, &patch.key, op, p)
        })?;
        path.push("value", |p| {
            Value::overwrite::<Target, Patch, O>(&mut target.value, &patch.value, op, p)
        })
    }
}

// KeyValue

impl<Write: Footprint, Read: Footprint> Footprint for KeyValue<Write, Read> {
    const SIZE: usize = Write::SIZE + Read::SIZE;
}

impl<Write: Load, Read: Load> Load for KeyValue<Write, Read> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let write = children.ask(l.field("write", "", Write::load))?;
            let read = children.ask(l.field("read", "", Read::load))?;
            children
                .node(write.zip(read))
                .map(|(write, read)| Self { write, read })
        })
    }
}

impl<Write: Transfer, Read: Transfer> Transfer for KeyValue<Write, Read> {
    type In<X: Memory> = KeyValue<Write::In<X>, Read::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let write = path.push("write", |p| Write::map::<From, To, O>(&from.write, op, p))?;
        let read = path.push("read", |p| Read::map::<From, To, O>(&from.read, op, p))?;
        Ok(KeyValue { write, read })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let write = path.push("write", |p| {
            Write::zip::<Base, Patch, Out, O>(&base.write, &patch.write, op, p)
        })?;
        let read = path.push("read", |p| {
            Read::zip::<Base, Patch, Out, O>(&base.read, &patch.read, op, p)
        })?;
        Ok(KeyValue { write, read })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("write", |p| {
            Write::overwrite::<Target, Patch, O>(&mut target.write, &patch.write, op, p)
        })?;
        path.push("read", |p| {
            Read::overwrite::<Target, Patch, O>(&mut target.read, &patch.read, op, p)
        })
    }
}

// Full

impl<Qkv: Footprint, Attend: Footprint, Project: Footprint> Footprint
    for Full<Qkv, Attend, Project>
{
    const SIZE: usize = Qkv::SIZE + Attend::SIZE + Project::SIZE;
}

impl<Qkv: Load, Attend: Load, Project: Load> Load for Full<Qkv, Attend, Project> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let qkv = children.ask(l.field("qkv", "", Qkv::load))?;
            let attend = children.ask(l.field("attend", "", Attend::load))?;
            let output = children.ask(l.field("output", "", Project::load))?;
            let node = match (qkv, attend, output) {
                (Some(qkv), Some(attend), Some(output)) => Some(Self {
                    qkv,
                    attend,
                    output,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Qkv: Transfer, Attend: Transfer, Project: Transfer> Transfer for Full<Qkv, Attend, Project> {
    type In<X: Memory> = Full<Qkv::In<X>, Attend::In<X>, Project::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let qkv = path.push("qkv", |p| Qkv::map::<From, To, O>(&from.qkv, op, p))?;
        let attend = path.push("attend", |p| {
            Attend::map::<From, To, O>(&from.attend, op, p)
        })?;
        let output = path.push("output", |p| {
            Project::map::<From, To, O>(&from.output, op, p)
        })?;
        Ok(Full {
            qkv,
            attend,
            output,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let qkv = path.push("qkv", |p| {
            Qkv::zip::<Base, Patch, Out, O>(&base.qkv, &patch.qkv, op, p)
        })?;
        let attend = path.push("attend", |p| {
            Attend::zip::<Base, Patch, Out, O>(&base.attend, &patch.attend, op, p)
        })?;
        let output = path.push("output", |p| {
            Project::zip::<Base, Patch, Out, O>(&base.output, &patch.output, op, p)
        })?;
        Ok(Full {
            qkv,
            attend,
            output,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("qkv", |p| {
            Qkv::overwrite::<Target, Patch, O>(&mut target.qkv, &patch.qkv, op, p)
        })?;
        path.push("attend", |p| {
            Attend::overwrite::<Target, Patch, O>(&mut target.attend, &patch.attend, op, p)
        })?;
        path.push("output", |p| {
            Project::overwrite::<Target, Patch, O>(&mut target.output, &patch.output, op, p)
        })
    }
}

// Unprojected

impl<Qkv: Footprint, Attend: Footprint> Footprint for Unprojected<Qkv, Attend> {
    const SIZE: usize = Qkv::SIZE + Attend::SIZE;
}

impl<Qkv: Load, Attend: Load> Load for Unprojected<Qkv, Attend> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let qkv = children.ask(l.field("qkv", "", Qkv::load))?;
            let attend = children.ask(l.field("attend", "", Attend::load))?;
            children
                .node(qkv.zip(attend))
                .map(|(qkv, attend)| Self { qkv, attend })
        })
    }
}

impl<Qkv: Transfer, Attend: Transfer> Transfer for Unprojected<Qkv, Attend> {
    type In<X: Memory> = Unprojected<Qkv::In<X>, Attend::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let qkv = path.push("qkv", |p| Qkv::map::<From, To, O>(&from.qkv, op, p))?;
        let attend = path.push("attend", |p| {
            Attend::map::<From, To, O>(&from.attend, op, p)
        })?;
        Ok(Unprojected { qkv, attend })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let qkv = path.push("qkv", |p| {
            Qkv::zip::<Base, Patch, Out, O>(&base.qkv, &patch.qkv, op, p)
        })?;
        let attend = path.push("attend", |p| {
            Attend::zip::<Base, Patch, Out, O>(&base.attend, &patch.attend, op, p)
        })?;
        Ok(Unprojected { qkv, attend })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("qkv", |p| {
            Qkv::overwrite::<Target, Patch, O>(&mut target.qkv, &patch.qkv, op, p)
        })?;
        path.push("attend", |p| {
            Attend::overwrite::<Target, Patch, O>(&mut target.attend, &patch.attend, op, p)
        })
    }
}

// Mlp

impl<Up: Footprint, Activation: Footprint, Down: Footprint> Footprint
    for Mlp<Up, Activation, Down>
{
    const SIZE: usize = Up::SIZE + Activation::SIZE + Down::SIZE;
}

impl<Up: Load, Activation: Load, Down: Load> Load for Mlp<Up, Activation, Down> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let up = children.ask(l.field("up", "", Up::load))?;
            let activation = children.ask(l.field("activation", "", Activation::load))?;
            let down = children.ask(l.field("down", "", Down::load))?;
            let node = match (up, activation, down) {
                (Some(up), Some(activation), Some(down)) => Some(Self {
                    up,
                    activation,
                    down,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Up: Transfer, Activation: Transfer, Down: Transfer> Transfer for Mlp<Up, Activation, Down> {
    type In<X: Memory> = Mlp<Up::In<X>, Activation::In<X>, Down::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let up = path.push("up", |p| Up::map::<From, To, O>(&from.up, op, p))?;
        let activation = path.push("activation", |p| {
            Activation::map::<From, To, O>(&from.activation, op, p)
        })?;
        let down = path.push("down", |p| Down::map::<From, To, O>(&from.down, op, p))?;
        Ok(Mlp {
            up,
            activation,
            down,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let up = path.push("up", |p| {
            Up::zip::<Base, Patch, Out, O>(&base.up, &patch.up, op, p)
        })?;
        let activation = path.push("activation", |p| {
            Activation::zip::<Base, Patch, Out, O>(&base.activation, &patch.activation, op, p)
        })?;
        let down = path.push("down", |p| {
            Down::zip::<Base, Patch, Out, O>(&base.down, &patch.down, op, p)
        })?;
        Ok(Mlp {
            up,
            activation,
            down,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("up", |p| {
            Up::overwrite::<Target, Patch, O>(&mut target.up, &patch.up, op, p)
        })?;
        path.push("activation", |p| {
            Activation::overwrite::<Target, Patch, O>(
                &mut target.activation,
                &patch.activation,
                op,
                p,
            )
        })?;
        path.push("down", |p| {
            Down::overwrite::<Target, Patch, O>(&mut target.down, &patch.down, op, p)
        })
    }
}

// Glu

impl<Gate: Footprint, Activation: Footprint, Up: Footprint, Multiply: Footprint, Down: Footprint>
    Footprint for Glu<Gate, Activation, Up, Multiply, Down>
{
    const SIZE: usize = Gate::SIZE + Activation::SIZE + Up::SIZE + Multiply::SIZE + Down::SIZE;
}

impl<Gate: Load, Activation: Load, Up: Load, Multiply: Load, Down: Load> Load
    for Glu<Gate, Activation, Up, Multiply, Down>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let gate_proj = children.ask(l.field("gate_proj", "gate_proj", Gate::load))?;
            let activation = children.ask(l.field("activation", "", Activation::load))?;
            let up_proj = children.ask(l.field("up_proj", "up_proj", Up::load))?;
            let multiply = children.ask(l.field("multiply", "", Multiply::load))?;
            let down_proj = children.ask(l.field("down_proj", "down_proj", Down::load))?;
            let node = match (gate_proj, activation, up_proj, multiply, down_proj) {
                (
                    Some(gate_proj),
                    Some(activation),
                    Some(up_proj),
                    Some(multiply),
                    Some(down_proj),
                ) => Some(Self {
                    gate_proj,
                    activation,
                    up_proj,
                    multiply,
                    down_proj,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Gate: Transfer, Activation: Transfer, Up: Transfer, Multiply: Transfer, Down: Transfer>
    Transfer for Glu<Gate, Activation, Up, Multiply, Down>
{
    type In<X: Memory> =
        Glu<Gate::In<X>, Activation::In<X>, Up::In<X>, Multiply::In<X>, Down::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let gate_proj = path.push("gate_proj", |p| {
            Gate::map::<From, To, O>(&from.gate_proj, op, p)
        })?;
        let activation = path.push("activation", |p| {
            Activation::map::<From, To, O>(&from.activation, op, p)
        })?;
        let up_proj = path.push("up_proj", |p| Up::map::<From, To, O>(&from.up_proj, op, p))?;
        let multiply = path.push("multiply", |p| {
            Multiply::map::<From, To, O>(&from.multiply, op, p)
        })?;
        let down_proj = path.push("down_proj", |p| {
            Down::map::<From, To, O>(&from.down_proj, op, p)
        })?;
        Ok(Glu {
            gate_proj,
            activation,
            up_proj,
            multiply,
            down_proj,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let gate_proj = path.push("gate_proj", |p| {
            Gate::zip::<Base, Patch, Out, O>(&base.gate_proj, &patch.gate_proj, op, p)
        })?;
        let activation = path.push("activation", |p| {
            Activation::zip::<Base, Patch, Out, O>(&base.activation, &patch.activation, op, p)
        })?;
        let up_proj = path.push("up_proj", |p| {
            Up::zip::<Base, Patch, Out, O>(&base.up_proj, &patch.up_proj, op, p)
        })?;
        let multiply = path.push("multiply", |p| {
            Multiply::zip::<Base, Patch, Out, O>(&base.multiply, &patch.multiply, op, p)
        })?;
        let down_proj = path.push("down_proj", |p| {
            Down::zip::<Base, Patch, Out, O>(&base.down_proj, &patch.down_proj, op, p)
        })?;
        Ok(Glu {
            gate_proj,
            activation,
            up_proj,
            multiply,
            down_proj,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("gate_proj", |p| {
            Gate::overwrite::<Target, Patch, O>(&mut target.gate_proj, &patch.gate_proj, op, p)
        })?;
        path.push("activation", |p| {
            Activation::overwrite::<Target, Patch, O>(
                &mut target.activation,
                &patch.activation,
                op,
                p,
            )
        })?;
        path.push("up_proj", |p| {
            Up::overwrite::<Target, Patch, O>(&mut target.up_proj, &patch.up_proj, op, p)
        })?;
        path.push("multiply", |p| {
            Multiply::overwrite::<Target, Patch, O>(&mut target.multiply, &patch.multiply, op, p)
        })?;
        path.push("down_proj", |p| {
            Down::overwrite::<Target, Patch, O>(&mut target.down_proj, &patch.down_proj, op, p)
        })
    }
}

// Moe

impl<R: Footprint, Shared: Footprint, Add: Footprint> Footprint for Moe<R, Shared, Add> {
    const SIZE: usize = R::SIZE + Shared::SIZE + Add::SIZE;
}

impl<R: Load, Shared: Load, Add: Load> Load for Moe<R, Shared, Add> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let routed = children.ask(l.field("routed", "", R::load))?;
            let shared = children.ask(l.field("shared", "", Shared::load))?;
            let add = children.ask(l.field("add", "", Add::load))?;
            let node = match (routed, shared, add) {
                (Some(routed), Some(shared), Some(add)) => Some(Self {
                    routed,
                    shared,
                    add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<R: Transfer, Shared: Transfer, Add: Transfer> Transfer for Moe<R, Shared, Add> {
    type In<X: Memory> = Moe<R::In<X>, Shared::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let routed = path.push("routed", |p| R::map::<From, To, O>(&from.routed, op, p))?;
        let shared = path.push("shared", |p| {
            Shared::map::<From, To, O>(&from.shared, op, p)
        })?;
        let add = path.push("add", |p| Add::map::<From, To, O>(&from.add, op, p))?;
        Ok(Moe {
            routed,
            shared,
            add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let routed = path.push("routed", |p| {
            R::zip::<Base, Patch, Out, O>(&base.routed, &patch.routed, op, p)
        })?;
        let shared = path.push("shared", |p| {
            Shared::zip::<Base, Patch, Out, O>(&base.shared, &patch.shared, op, p)
        })?;
        let add = path.push("add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.add, &patch.add, op, p)
        })?;
        Ok(Moe {
            routed,
            shared,
            add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("routed", |p| {
            R::overwrite::<Target, Patch, O>(&mut target.routed, &patch.routed, op, p)
        })?;
        path.push("shared", |p| {
            Shared::overwrite::<Target, Patch, O>(&mut target.shared, &patch.shared, op, p)
        })?;
        path.push("add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.add, &patch.add, op, p)
        })
    }
}

// Routed

impl<Router: Footprint, Experts: Footprint, Weighting: Footprint> Footprint
    for Routed<Router, Experts, Weighting>
{
    const SIZE: usize = Router::SIZE + Experts::SIZE + Weighting::SIZE;
}

impl<Router: Load, Experts: Load, Weighting: Load> Load for Routed<Router, Experts, Weighting> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let router = children.ask(l.field("router", "", Router::load))?;
            let experts = children.ask(l.field("experts", "", Experts::load))?;
            let weight = children.ask(l.field("weight", "", Weighting::load))?;
            let node = match (router, experts, weight) {
                (Some(router), Some(experts), Some(weight)) => Some(Self {
                    router,
                    experts,
                    weight,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Router: Transfer, Experts: Transfer, Weighting: Transfer> Transfer
    for Routed<Router, Experts, Weighting>
{
    type In<X: Memory> = Routed<Router::In<X>, Experts::In<X>, Weighting::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let router = path.push("router", |p| {
            Router::map::<From, To, O>(&from.router, op, p)
        })?;
        let experts = path.push("experts", |p| {
            Experts::map::<From, To, O>(&from.experts, op, p)
        })?;
        let weight = path.push("weight", |p| {
            Weighting::map::<From, To, O>(&from.weight, op, p)
        })?;
        Ok(Routed {
            router,
            experts,
            weight,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let router = path.push("router", |p| {
            Router::zip::<Base, Patch, Out, O>(&base.router, &patch.router, op, p)
        })?;
        let experts = path.push("experts", |p| {
            Experts::zip::<Base, Patch, Out, O>(&base.experts, &patch.experts, op, p)
        })?;
        let weight = path.push("weight", |p| {
            Weighting::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        Ok(Routed {
            router,
            experts,
            weight,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("router", |p| {
            Router::overwrite::<Target, Patch, O>(&mut target.router, &patch.router, op, p)
        })?;
        path.push("experts", |p| {
            Experts::overwrite::<Target, Patch, O>(&mut target.experts, &patch.experts, op, p)
        })?;
        path.push("weight", |p| {
            Weighting::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })
    }
}

// ExpertMlp

impl<Gate: Footprint, Activation: Footprint, Up: Footprint, Multiply: Footprint, Down: Footprint>
    Footprint for ExpertMlp<Gate, Activation, Up, Multiply, Down>
{
    const SIZE: usize = Gate::SIZE + Activation::SIZE + Up::SIZE + Multiply::SIZE + Down::SIZE;
}

impl<Gate: Load, Activation: Load, Up: Load, Multiply: Load, Down: Load> Load
    for ExpertMlp<Gate, Activation, Up, Multiply, Down>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let gate = children.ask(l.field("gate", "", Gate::load))?;
            let activation = children.ask(l.field("activation", "", Activation::load))?;
            let up = children.ask(l.field("up", "", Up::load))?;
            let multiply = children.ask(l.field("multiply", "", Multiply::load))?;
            let down = children.ask(l.field("down", "", Down::load))?;
            let node = match (gate, activation, up, multiply, down) {
                (Some(gate), Some(activation), Some(up), Some(multiply), Some(down)) => {
                    Some(Self {
                        gate,
                        activation,
                        up,
                        multiply,
                        down,
                    })
                }
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Gate: Transfer, Activation: Transfer, Up: Transfer, Multiply: Transfer, Down: Transfer>
    Transfer for ExpertMlp<Gate, Activation, Up, Multiply, Down>
{
    type In<X: Memory> =
        ExpertMlp<Gate::In<X>, Activation::In<X>, Up::In<X>, Multiply::In<X>, Down::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let gate = path.push("gate", |p| Gate::map::<From, To, O>(&from.gate, op, p))?;
        let activation = path.push("activation", |p| {
            Activation::map::<From, To, O>(&from.activation, op, p)
        })?;
        let up = path.push("up", |p| Up::map::<From, To, O>(&from.up, op, p))?;
        let multiply = path.push("multiply", |p| {
            Multiply::map::<From, To, O>(&from.multiply, op, p)
        })?;
        let down = path.push("down", |p| Down::map::<From, To, O>(&from.down, op, p))?;
        Ok(ExpertMlp {
            gate,
            activation,
            up,
            multiply,
            down,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let gate = path.push("gate", |p| {
            Gate::zip::<Base, Patch, Out, O>(&base.gate, &patch.gate, op, p)
        })?;
        let activation = path.push("activation", |p| {
            Activation::zip::<Base, Patch, Out, O>(&base.activation, &patch.activation, op, p)
        })?;
        let up = path.push("up", |p| {
            Up::zip::<Base, Patch, Out, O>(&base.up, &patch.up, op, p)
        })?;
        let multiply = path.push("multiply", |p| {
            Multiply::zip::<Base, Patch, Out, O>(&base.multiply, &patch.multiply, op, p)
        })?;
        let down = path.push("down", |p| {
            Down::zip::<Base, Patch, Out, O>(&base.down, &patch.down, op, p)
        })?;
        Ok(ExpertMlp {
            gate,
            activation,
            up,
            multiply,
            down,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("gate", |p| {
            Gate::overwrite::<Target, Patch, O>(&mut target.gate, &patch.gate, op, p)
        })?;
        path.push("activation", |p| {
            Activation::overwrite::<Target, Patch, O>(
                &mut target.activation,
                &patch.activation,
                op,
                p,
            )
        })?;
        path.push("up", |p| {
            Up::overwrite::<Target, Patch, O>(&mut target.up, &patch.up, op, p)
        })?;
        path.push("multiply", |p| {
            Multiply::overwrite::<Target, Patch, O>(&mut target.multiply, &patch.multiply, op, p)
        })?;
        path.push("down", |p| {
            Down::overwrite::<Target, Patch, O>(&mut target.down, &patch.down, op, p)
        })
    }
}
