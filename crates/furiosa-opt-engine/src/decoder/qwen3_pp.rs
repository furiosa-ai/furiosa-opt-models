//! Qwen3-0.6B pipeline roots registered by the decoder engine.

use super::{Output, Root};
use crate::{Checkpoint, Load, LoadError};
use furiosa_opt_models::Module;
use furiosa_opt_models::load::Context as LoadContext;
use furiosa_opt_models::models::Implements;
use furiosa_opt_models::models::decoder::attention::{Geometry, qwen3};
use furiosa_opt_models::models::decoder::form;
use furiosa_opt_models::models::decoder::launch;
use furiosa_opt_std::prelude::*;
use std::convert::Infallible;

type Qwen3Small = qwen3::Size<"0.6B">;
type Qwen3FirstLaunch = qwen3::stages::FirstLaunch<Qwen3Small, form::Affine, 28, 14>;
type Qwen3LastLaunch = qwen3::stages::LastLaunch<Qwen3Small, form::Affine, 28, 14, 14>;

/// Engine metadata and output adapter for the first Qwen3-0.6B PP stage.
#[derive(DeviceSend)]
pub(crate) struct Qwen3FirstRoot(Qwen3FirstLaunch);

impl Implements for Qwen3FirstRoot {
    const SIZE: &'static str = <launch::Model<Qwen3Small, form::Affine> as Implements>::SIZE;
    const CLASS: furiosa_opt_models::models::Class =
        <launch::Model<Qwen3Small, form::Affine> as Implements>::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        <launch::Model<Qwen3Small, form::Affine> as Implements>::scope(source)
    }
}

impl<'a> Load<&'a Checkpoint> for Qwen3FirstRoot {
    fn load(context: &mut LoadContext<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        Qwen3FirstLaunch::load(context, checkpoint).map(Self)
    }
}

impl Root for Qwen3FirstRoot {
    const OUTPUT: Output = Output::Hidden;
    const LAYERS: usize = 14;
    const STAGE_RANGE: Option<(usize, usize)> = Some((0, 14));

    type Size = Qwen3Small;
    type Place = launch::Values<Qwen3Small>;
    type Row = m![{ Symbol<<Qwen3Small as Geometry>::Hidden> }];
    type Adapting = Infallible;
    type LayerStates<L> = [L; 14];
}

impl<'i, 'a, 's, 'b>
    Module<
        &'i mut launch::Input<'a, Qwen3Small>,
        (),
        launch::State<
            's,
            Qwen3Small,
            launch::Stack<'b, [launch::Layer; 14]>,
            launch::Values<Qwen3Small>,
        >,
    > for Qwen3FirstRoot
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        env: (),
        state: launch::State<
            's,
            Qwen3Small,
            launch::Stack<'b, [launch::Layer; 14]>,
            launch::Values<Qwen3Small>,
        >,
        input: &'i mut launch::Input<'a, Qwen3Small>,
    ) {
        self.0.forward(device, env, state, input)
    }
}

/// Engine metadata and logits adapter for the final Qwen3-0.6B PP stage.
#[derive(DeviceSend)]
pub(crate) struct Qwen3LastLogitsRoot(Qwen3LastLaunch);

impl Implements for Qwen3LastLogitsRoot {
    const SIZE: &'static str = <launch::Model<Qwen3Small, form::Affine> as Implements>::SIZE;
    const CLASS: furiosa_opt_models::models::Class =
        <launch::Model<Qwen3Small, form::Affine> as Implements>::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        <launch::Model<Qwen3Small, form::Affine> as Implements>::scope(source)
    }
}

impl<'a> Load<&'a Checkpoint> for Qwen3LastLogitsRoot {
    fn load(context: &mut LoadContext<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        Qwen3LastLaunch::load(context, checkpoint).map(Self)
    }
}

impl Root for Qwen3LastLogitsRoot {
    const OUTPUT: Output = Output::Logits;
    const LAYERS: usize = 14;
    const STAGE_RANGE: Option<(usize, usize)> = Some((14, 28));
    const STAGE_INPUT_WIDTH: Option<usize> = Some(1024);

    type Size = Qwen3Small;
    type Place = launch::Logits<Qwen3Small>;
    type Row = m![{ Symbol<<Qwen3Small as Geometry>::Vocabulary> }];
    type Adapting = Infallible;
    type LayerStates<L> = [L; 14];
}

impl<'i, 'a, 's, 'b>
    Module<
        &'i mut launch::Input<'a, Qwen3Small>,
        (),
        launch::State<
            's,
            Qwen3Small,
            launch::Stack<'b, [launch::Layer; 14]>,
            launch::Logits<Qwen3Small>,
        >,
    > for Qwen3LastLogitsRoot
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        env: (),
        state: launch::State<
            's,
            Qwen3Small,
            launch::Stack<'b, [launch::Layer; 14]>,
            launch::Logits<Qwen3Small>,
        >,
        input: &'i mut launch::Input<'a, Qwen3Small>,
    ) {
        self.0.forward(device, env, state, input)
    }
}

/// Engine metadata and greedy-token adapter for the final Qwen3-0.6B PP stage.
#[derive(DeviceSend)]
pub(crate) struct Qwen3LastRoot(Qwen3LastLaunch);

impl Implements for Qwen3LastRoot {
    const SIZE: &'static str = <launch::Model<Qwen3Small, form::Affine> as Implements>::SIZE;
    const CLASS: furiosa_opt_models::models::Class =
        <launch::Model<Qwen3Small, form::Affine> as Implements>::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        <launch::Model<Qwen3Small, form::Affine> as Implements>::scope(source)
    }
}

impl<'a> Load<&'a Checkpoint> for Qwen3LastRoot {
    fn load(context: &mut LoadContext<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        Qwen3LastLaunch::load(context, checkpoint).map(Self)
    }
}

impl Root for Qwen3LastRoot {
    const OUTPUT: Output = Output::Tokens;
    const LAYERS: usize = 14;
    const STAGE_RANGE: Option<(usize, usize)> = Some((14, 28));
    const STAGE_INPUT_WIDTH: Option<usize> = Some(1024);

    type Size = Qwen3Small;
    type Place = launch::Tokens<Qwen3Small>;
    type Row = m![1];
    type Adapting = Infallible;
    type LayerStates<L> = [L; 14];
}

impl<'i, 'a, 's, 'b>
    Module<
        &'i mut launch::Input<'a, Qwen3Small>,
        (),
        launch::State<
            's,
            Qwen3Small,
            launch::Stack<'b, [launch::Layer; 14]>,
            launch::Tokens<Qwen3Small>,
        >,
    > for Qwen3LastRoot
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        env: (),
        state: launch::State<
            's,
            Qwen3Small,
            launch::Stack<'b, [launch::Layer; 14]>,
            launch::Tokens<Qwen3Small>,
        >,
        input: &'i mut launch::Input<'a, Qwen3Small>,
    ) {
        self.0.forward(device, env, state, input)
    }
}
