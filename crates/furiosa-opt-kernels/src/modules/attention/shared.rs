//! Attention whose queries read the keys and values another layer wrote, without writing them.

use super::Context;
use crate::Module;
use furiosa_opt_std::prelude::Device;

/// Queries attend to K/V written by another layer; this module does not write the cache.
pub struct Shared<Query, Position, Read, Attend, Project> {
    pub query: Query,
    pub positions: Position,
    pub read: Read,
    pub attend: Attend,
    pub output: Project,
}

/// The env is the call's context; the state holds a read-only view of the cache another layer wrote.
impl<
    'e,
    's,
    'c,
    X,
    C,
    PositionOperand,
    WriteOperand,
    ReadOperand,
    ProjectedQuery,
    PositionedQuery,
    K,
    V,
    Y,
    Z,
    Query,
    Position,
    Read,
    Attend,
    Project,
>
    Module<(
        &X,
        &'e Context<PositionOperand, WriteOperand, ReadOperand>,
        &'s mut &'c C,
    )> for Shared<Query, Position, Read, Attend, Project>
where
    Query: for<'x> Module<&'x X, Output = ProjectedQuery>,
    Position: Module<(ProjectedQuery, &'e PositionOperand), Output = PositionedQuery>,
    Read: Module<(&'c C, &'e ReadOperand), Output = (K, V)>,
    Attend: for<'b> Module<(&'b PositionedQuery, &'b K, &'b V, &'e ReadOperand), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, context, cache): (
            &X,
            &'e Context<PositionOperand, WriteOperand, ReadOperand>,
            &'s mut &'c C,
        ),
    ) -> Self::Output {
        let queries = self.query.forward(&mut *device, input);
        let queries = self
            .positions
            .forward(&mut *device, (queries, &context.positions));
        let (keys, values) = self.read.forward(&mut *device, (*cache, &context.read));
        let hidden = self
            .attend
            .forward(&mut *device, (&queries, &keys, &values, &context.read));
        self.output.forward(device, &hidden)
    }
}
