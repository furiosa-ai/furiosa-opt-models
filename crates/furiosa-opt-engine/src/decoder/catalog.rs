//! Catalog roots adapt model launches to the framework-neutral decoder API.

use super::*;

/// A root of the decoder family's catalog, which a call launches once: of the size `Size`, writing
/// each selected row's output, `Row` elements, into `Place` in order, its projections running
/// with the adapters `Adapting` gives.
pub trait Root {
    /// Output mode produced by this root.
    const OUTPUT: Output;

    /// Number of checkpoint layers owned by this decoder root.
    const LAYERS: usize = <Self::Size as Geometry>::LAYERS;

    /// Exact global layer interval this catalog root owns, or no interval for a whole model.
    const STAGE_RANGE: Option<(usize, usize)> = None;

    /// Hidden width this stage consumes from its predecessor, or `None` for token input.
    const STAGE_INPUT_WIDTH: Option<usize> = None;

    /// Chip count required by this single-chip catalog launch.
    ///
    /// The generic catalog adapter checks this is one. A parallel root must implement `Decoder`
    /// with placement-specific tensor and cache axes instead of overriding this to claim TP.
    const CHIPS: usize = 1;

    /// Exact topologies executable by this single-chip catalog launch.
    ///
    /// The generic catalog adapter checks that every entry is TP1/PP1.
    const TOPOLOGIES: &'static [ModelTopology] = &[ModelTopology::SINGLE];

    /// Whether this root is selected when no chip count is requested.
    const DEFAULT_TOPOLOGY: bool = true;

    type Size: Geometry + Decode + 'static;
    type Place: Place;
    type Row: M;
    type Adapting: Adapting<Self::Size>;
    /// Runtime state slots for this root's owned layers; slot count must equal `LAYERS`.
    type LayerStates<L>;
}

/// A catalog root adapted to the generic one-launch decoder contract.
///
/// Keeping the adapter on a wrapper leaves `Decoder` open for model-specific implementations that
/// need different cache layouts or launch sequences, including tensor-parallel roots.
pub(crate) struct CatalogDecoder<R>(R);

impl<R: Implements> Implements for CatalogDecoder<R> {
    const SIZE: &'static str = R::SIZE;
    const CLASS: furiosa_opt_models::models::Class = R::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        R::scope(source)
    }
}

impl<'a, R> Load<&'a Checkpoint> for CatalogDecoder<R>
where
    R: Load<&'a Checkpoint>,
{
    fn load(context: &mut LoadContext<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        R::load(context, checkpoint).map(Self)
    }
}

/// The causal model writes the selected rows' tokens; its projections' form runs its adapters.
impl<S: Geometry + Decode + 'static, B, P: Adapting<S>> Root
    for ForCausalLM<S, launch::Over<S, B, P>, LmHead<S, Hbm>, P>
{
    const OUTPUT: Output = Output::Tokens;

    type Size = S;
    type Place = launch::Tokens<S>;
    type Row = m![1];
    type Adapting = P;
    type LayerStates<L> = S::Layers<L>;
}

/// The causal model writes full vocabulary logits for host-side sampling.
impl<S: Geometry + Decode + 'static, B, P: Adapting<S>> Root
    for ForCausalLM<
        S,
        launch::Over<S, B, P>,
        furiosa_opt_models::models::decoder::attention::qwen3::LogitsHead<S, Hbm>,
        P,
    >
{
    const OUTPUT: Output = Output::Logits;

    type Size = S;
    type Place = launch::Logits<S>;
    type Row = m![{ Symbol<<S as Geometry>::Vocabulary> }];
    type Adapting = P;
    type LayerStates<L> = S::Layers<L>;
}

/// The base model writes the selected rows' hidden values; its projections' form runs its
/// adapters.
impl<S: Geometry + Decode + 'static, B, P: Adapting<S>> Root for launch::Over<S, B, P> {
    const OUTPUT: Output = Output::Hidden;

    type Size = S;
    type Place = launch::Values<S>;
    type Row = m![{ Symbol<<S as Geometry>::Hidden> }];
    type Adapting = P;
    type LayerStates<L> = S::Layers<L>;
}

/// The sequence classifier writes the selected rows' scores, label columns first; it runs no
/// adapter.
impl<S: Geometry + Decode + 'static, B, P> Root
    for ForSequenceClassification<S, launch::Over<S, B, P>, Classifier<<S as Geometry>::Hidden>, P>
{
    const OUTPUT: Output = Output::Scores;

    type Size = S;
    type Place = launch::Scores<S>;
    type Row = m![{ Symbol<Columns> }];
    type Adapting = Infallible;
    type LayerStates<L> = S::Layers<L>;
}

/// Block-scaled FP8 Qwen3-8B writes the selected rows' tokens; it runs no adapter.
impl Root for fp8::ForCausalLM {
    const OUTPUT: Output = Output::Tokens;

    type Size = Size8B;
    type Place = launch::Tokens<Size8B>;
    type Row = m![1];
    type Adapting = Infallible;
    type LayerStates<L> = <Size8B as Geometry>::Layers<L>;
}

/// NVFP4 Llama 3.1 8B writes the selected rows' tokens; it runs no adapter.
impl<M: llama::nvfp4::Mode> Root for llama::nvfp4::ForCausalLM<M> {
    const OUTPUT: Output = Output::Tokens;

    type Size = llama::nvfp4::Size;
    type Place = launch::Tokens<llama::nvfp4::Size>;
    type Row = m![1];
    type Adapting = Infallible;
    type LayerStates<L> = <llama::nvfp4::Size as Geometry>::Layers<L>;
}

impl Root for llama::fp8::ForCausalLM {
    const OUTPUT: Output = Output::Tokens;

    type Size = llama::fp8::Size;
    type Place = launch::Tokens<llama::fp8::Size>;
    type Row = m![1];
    type Adapting = Infallible;
    type LayerStates<L> = <llama::fp8::Size as Geometry>::Layers<L>;
}

type Size8B = furiosa_opt_models::models::decoder::attention::qwen3::Size<"8B">;

/// The adapters a call of a root of the size `S` may run its rows with: LoRA terms of every dense
/// BF16 projection, or none.
pub trait Adapting<S: Geometry + Decode + 'static> {
    /// An adapter: a PEFT checkpoint loaded as the root's adapter tree, or `Infallible`.
    type Adapter: Send + Sync + 'static;
    /// Each layer's projections' states in a call that runs [`SLOTS`] adapters.
    type States<'t>: States;
    /// Adapters a call runs at most.
    const ADAPTERS: usize;

    /// `checkpoint`, a PEFT LoRA checkpoint, loaded onto `device` as an adapter.
    fn adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Self::Adapter, LoadError>;

    /// Layer `layer`'s states with the call's adapters `held` and their `selections`.
    fn states<'t>(
        held: [&'t Self::Adapter; SLOTS],
        layer: usize,
        selections: &'t launch::Selections<S, SLOTS>,
    ) -> Self::States<'t>;
}

/// Dense BF16 projections add each adapter's update of the rows it selects.
impl<S: Geometry + Decode + 'static> Adapting<S> for form::Affine
where
    launch::Adapter<S, Hbm>:
        Send + Sync + 'static + for<'h> Load<&'h launch::Adapter<S, lora::Staged>>,
    launch::Adapter<S, lora::Staged>: for<'c> Load<&'c Checkpoint>,
    <S as Geometry>::Layers<launch::Terms<S, Hbm>>: AsRef<[launch::Terms<S, Hbm>]>,
{
    type Adapter = launch::Adapter<S, Hbm>;
    type States<'t> = launch::Adapted<'t, S, SLOTS>;
    const ADAPTERS: usize = SLOTS;

    // A PEFT checkpoint's terms are built on host from the checkpoint read once, then uploaded.
    fn adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Self::Adapter, LoadError> {
        lora::load::<launch::Adapter<S, Hbm>, launch::Adapter<S, lora::Staged>>(checkpoint, device)
    }

    fn states<'t>(
        held: [&'t Self::Adapter; SLOTS],
        layer: usize,
        selections: &'t launch::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        launch::adapted(held, layer, selections)
    }
}

/// Channel-scaled projections add no update: their roots run no adapter.
impl<S: Geometry + Decode + 'static> Adapting<S> for form::ChannelScaled {
    type Adapter = Infallible;
    type States<'t> = ();
    const ADAPTERS: usize = 0;

    fn adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Infallible, LoadError> {
        <Infallible as Adapting<S>>::adapter(checkpoint, device)
    }

    fn states<'t>(
        held: [&'t Infallible; SLOTS],
        _: usize,
        _: &'t launch::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        match *held[0] {}
    }
}

/// A root that runs no adapter refuses a load of one; no call holds one.
impl<S: Geometry + Decode + 'static> Adapting<S> for Infallible {
    type Adapter = Infallible;
    type States<'t> = ();
    const ADAPTERS: usize = 0;

    fn adapter(_: &Checkpoint, _: &mut Device) -> Result<Infallible, LoadError> {
        Err(LoadError::Unsupported {
            name: "adapters".into(),
            reason: "the decoder's projections take no adapter".into(),
        })
    }

    fn states<'t>(
        held: [&'t Infallible; SLOTS],
        _: usize,
        _: &'t launch::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        match *held[0] {}
    }
}

/// What a launch writes of each selected row, named by its element type: a token in I32, hidden
/// values in BF16, scores in FP32.
pub trait Place: DeviceOutput {
    /// The element type of the rows a call returns.
    type Scalar: Scalar;
    /// What a call returns of each kept row.
    const OUTPUT: Output;

    fn into_buffer(self) -> HbmBuffer;
}

impl<E: M> Place for furiosa_opt_std::prelude::HbmTensor<i32, Chip, E> {
    type Scalar = i32;
    const OUTPUT: Output = Output::Tokens;

    fn into_buffer(self) -> HbmBuffer {
        furiosa_opt_std::prelude::HbmTensor::into_buffer(self)
    }
}

impl<E: M> Place for furiosa_opt_std::prelude::HbmTensor<bf16, Chip, E> {
    type Scalar = bf16;
    const OUTPUT: Output = Output::Hidden;

    fn into_buffer(self) -> HbmBuffer {
        furiosa_opt_std::prelude::HbmTensor::into_buffer(self)
    }
}

impl<E: M> Place for furiosa_opt_std::prelude::HbmTensor<f32, Chip, E> {
    type Scalar = f32;
    const OUTPUT: Output = Output::Scores;

    fn into_buffer(self) -> HbmBuffer {
        furiosa_opt_std::prelude::HbmTensor::into_buffer(self)
    }
}

/// A catalog root as a decoder: a call plans its rows' positions, cache slots, attention work and
/// selected rows on the host, then launches the root once over one view of every layer's blocks,
/// each layer's an equal range in layer order, which writes the selected rows' outputs in kept
/// order; a call that runs adapters passes each layer's projections their terms and selections of
/// the rows. Under a fixed tiling every row is a work item, so a launch holds the size's call rows.
impl<R> Decoder for CatalogDecoder<R>
where
    R: Root + DeviceSend + Send + Sync,
    for<'t> R::LayerStates<launch::Layer<Held<'t, R>>>:
        TryFrom<Vec<launch::Layer<Held<'t, R>>>> + DeviceSend,
    R::LayerStates<launch::Layer>: TryFrom<Vec<launch::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<'s, R::Size, launch::Stack<'b, R::LayerStates<launch::Layer>>, R::Place>,
            Output = (),
        >,
    for<'i, 'a, 's, 'b, 't> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<
                's,
                R::Size,
                launch::Stack<'b, R::LayerStates<launch::Layer<Held<'t, R>>>>,
                R::Place,
            >,
            Output = (),
        >,
{
    const OUTPUT: Output = R::OUTPUT;
    const OUTPUT_WIDTH: Option<usize> = Some(R::Row::SIZE);
    const LAYERS: usize = R::LAYERS;
    const STAGE_RANGE: Option<(usize, usize)> = R::STAGE_RANGE;
    const CHIPS: usize = {
        assert!(
            R::CHIPS == 1,
            "generic catalog decoder roots use a single-chip tensor layout"
        );
        R::CHIPS
    };
    const TOPOLOGIES: &'static [ModelTopology] = {
        assert!(
            R::TOPOLOGIES.len() == 1,
            "generic catalog decoder roots declare only TP1/PP1"
        );
        assert!(
            R::TOPOLOGIES[0].tensor_parallel() == 1 && R::TOPOLOGIES[0].pipeline_parallel() == 1,
            "generic catalog decoder roots declare only TP1/PP1"
        );
        R::TOPOLOGIES
    };
    const DEFAULT_TOPOLOGY: bool = R::DEFAULT_TOPOLOGY;
    const ADAPTERS: usize = <R::Adapting as Adapting<R::Size>>::ADAPTERS;
    type Output = Rows<<R::Place as Place>::Scalar, R::Row>;
    type Layers = Blocks<KvHeads, Head>;
    type Adapter = <R::Adapting as Adapting<R::Size>>::Adapter;

    fn limits(&self, tiling: Tiling) -> Limits {
        let mut limits = limits::<R::Size>(R::LAYERS, Self::ADAPTERS, tiling);
        limits.stage_input_width = R::STAGE_INPUT_WIDTH;
        limits
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        let layers = (storage.iter())
            .map(|layer| layer.alias(..).map_err(io::Error::other))
            .collect::<io::Result<Vec<_>>>()?;
        Blocks::from_buffers(layers)
    }

    fn adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Self::Adapter, LoadError> {
        <R::Adapting as Adapting<R::Size>>::adapter(checkpoint, device)
    }

    // The root is captured and launched in place, never held across an await: that `Send` check
    // erases lifetimes and cannot prove the root's higher-ranked bounds.
    fn call_tracked(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<Submission<Self::Output>>> + Send {
        run_catalog(self, device, layers, batch, tiling, None)
    }

    fn call_stage_tracked(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        input: StageInput<'_>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<Submission<Self::Output>>> + Send {
        let activation = match input {
            StageInput::Tokens => None,
            StageInput::Activations(activations) => Some(activations),
        };
        run_catalog(self, device, layers, batch, tiling, activation)
    }
}

/// Prepare one catalog launch, with optional activation rows from a previous PP stage.
async fn run_catalog<R>(
    decoder: &CatalogDecoder<R>,
    device: &mut Device,
    layers: &mut Blocks<KvHeads, Head>,
    batch: Batch<'_, <R::Adapting as Adapting<R::Size>>::Adapter>,
    tiling: Tiling,
    activation: Option<&HbmTensor>,
) -> io::Result<Submission<Rows<<R::Place as Place>::Scalar, R::Row>>>
where
    R: Root + DeviceSend + Send + Sync,
    for<'t> R::LayerStates<launch::Layer<Held<'t, R>>>:
        TryFrom<Vec<launch::Layer<Held<'t, R>>>> + DeviceSend,
    R::LayerStates<launch::Layer>: TryFrom<Vec<launch::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<'s, R::Size, launch::Stack<'b, R::LayerStates<launch::Layer>>, R::Place>,
            Output = (),
        >,
    for<'i, 'a, 's, 'b, 't> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<
                's,
                R::Size,
                launch::Stack<'b, R::LayerStates<launch::Layer<Held<'t, R>>>>,
                R::Place,
            >,
            Output = (),
        >,
{
    let root = &decoder.0;
    let mut reads = batch.operands::<
        launch::Capacity<R::Size>,
        <R::Size as Decode>::Reach,
        <R::Size as Decode>::Sequences,
        KvHeads,
        <R::Size as Geometry>::Groups,
        Head,
        launch::Waves<R::Size>,
        <R::Size as Decode>::Windows,
    >(0, tiling)?;
    if let Some(binding) = batch.adapters() {
        reads.extend(binding.selections::<launch::Capacity<R::Size>, Rank<1>>());
        reads.extend(binding.selections::<launch::Capacity<R::Size>, Rank<2>>());
    }
    let stage_activations = match activation {
        Some(activations) => Some(stage_activation_buffer::<R>(device, activations).await?),
        None => None,
    };
    // ponytail: placed each call; a load-lifetime place would spare two small uploads a call.
    let masks = Masks::<<R::Size as Decode>::Windows>::new(device).await?;
    // Stage the launch's varying operands after all their reads are planned.
    let (staged, views) = batch
        .stage::<
            launch::Capacity<R::Size>,
            Tables<launch::Capacity<R::Size>, <R::Size as Decode>::Windows>,
            Chip,
        >(device, &reads, (0, Table::Blocks))
        .await?;
    let mut views = views.into_iter();
    let mut next = || (views.next()).ok_or_else(|| io::Error::other("a read array is missing"));
    let operands: launch::Operands<R::Size> = key_value::Operands {
        batch: key_value::Batch {
            positions: alias(&next()?, ..)?,
            slot: alias(&next()?, ..)?,
        },
        work: launch::Work::<R::Size>::bind(&mut next, &masks)?,
        selected: Selected {
            live: alias(&next()?, ..)?,
            rows: alias(&next()?, ..)?,
        },
        slots: PhantomData,
    };
    let tokens: launch::Ids<R::Size> = alias(&staged.tokens, ..)?;
    let stage_activations = match stage_activations {
        Some(buffer) => buffer,
        None => staged.tokens.alias(..).map_err(io::Error::other)?,
    };
    let mut input: launch::Input<'_, R::Size> =
        launch::Input::new(tokens, staged.count, &operands, stage_activations);
    let place = DeviceOutput::alloc(device).map_err(io::Error::other)?;
    let (place, completion) = match batch.adapters() {
        None => {
            let slots = (0..R::LAYERS).map(|_| <launch::Layer>::default()).collect();
            submit(device, root, &mut input, (layers, slots), place)?
        }
        Some(binding) => {
            let selections = (
                adapters::selected::<launch::Capacity<R::Size>, Rank<1>>(&mut next)?,
                adapters::selected::<launch::Capacity<R::Size>, Rank<2>>(&mut next)?,
            );
            let held = binding.held();
            let slots = (0..R::LAYERS)
                .map(|at| -> launch::Layer<Held<'_, R>> {
                    let states = <R::Adapting as Adapting<R::Size>>::states(held, at, &selections);
                    (Default::default(), states)
                })
                .collect();
            submit(device, root, &mut input, (layers, slots), place)?
        }
    };
    let rows = Rows::new(&place.into_buffer(), 0..batch.kept().len())?;
    Ok(Submission::new(rows, completion))
}

/// Pad one stage's exact row-major activation input to its compiled launch capacity.
async fn stage_activation_buffer<R: Root>(
    device: &mut Device,
    activations: &HbmTensor,
) -> io::Result<HbmBuffer> {
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
    let Some(width) = R::STAGE_INPUT_WIDTH else {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "decoder root does not accept a previous-stage activation",
        ));
    };
    if activations.dtype != dtype::<bf16>()? || activations.shape.len() != 2 {
        return Err(invalid("pipeline activation must be a BF16 matrix"));
    }
    if activations.shape[0] == 0 || activations.shape[1] != width {
        return Err(invalid(
            "pipeline activation does not match the root hidden width",
        ));
    }
    let row_bytes = width
        .checked_mul(std::mem::size_of::<bf16>())
        .ok_or_else(|| invalid("pipeline activation row size overflows"))?;
    let source_bytes = activations.shape[0]
        .checked_mul(row_bytes)
        .ok_or_else(|| invalid("pipeline activation size overflows"))?;
    if activations.buffer.size() != source_bytes {
        return Err(invalid(
            "pipeline activation shape does not match its buffer",
        ));
    }
    let capacity_bytes = launch::Capacity::<R::Size>::SIZE
        .checked_mul(row_bytes)
        .ok_or_else(|| invalid("pipeline activation capacity overflows"))?;
    if activations.shape[0] > launch::Capacity::<R::Size>::SIZE {
        return Err(invalid(
            "pipeline activation exceeds the compiled row capacity",
        ));
    }
    if source_bytes == capacity_bytes {
        return activations.buffer.alias(..).map_err(io::Error::other);
    }

    let mut host = vec![0; capacity_bytes];
    activations
        .buffer
        .slice(0, ..)
        .map_err(io::Error::other)?
        .to_host(&mut device.pdma)
        .output(&mut host[..source_bytes])
        .await
        .map_err(io::Error::other)?;
    let mut buffer = HbmBuffer::alloc(device, capacity_bytes).map_err(io::Error::other)?;
    let destination = buffer.slice_mut(.., ..).map_err(io::Error::other)?;
    device
        .pdma
        .to_hbm([(HostBufferSlice::from(&host[..]), destination)])
        .await
        .map_err(io::Error::other)?;
    Ok(buffer)
}

/// What each layer's projections of the root `R` run with in a call of adapters.
type Held<'t, R> = <<R as Root>::Adapting as Adapting<<R as Root>::Size>>::States<'t>;

/// What a launch of the size `S` holds, its rows tiled as `tiling` says: the context its size is
/// compiled for, one paged group of every layer's blocks, `adapters` adapters, and the launch's
/// rows; a fixed tiling attends every row as a work item, so it holds the size's call rows, which
/// its items hold over the whole context.
fn limits<S: Geometry + Decode + 'static>(
    layers: usize,
    adapters: usize,
    tiling: Tiling,
) -> Limits {
    let rows = match tiling {
        Tiling::Fixed => S::Rows::SIZE,
        Tiling::Adaptive => launch::Capacity::<S>::SIZE,
    };
    Limits {
        window: launch::Positions::<S>::SIZE,
        rows,
        prompt_slots: match tiling {
            Tiling::Adaptive => Some(S::Sequences::SIZE),
            Tiling::Fixed => None,
        },
        cache: CacheSpec {
            pools: vec![Pool {
                block: Block::SIZE,
                bytes: Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize,
            }],
            groups: vec![Group {
                pool: 0,
                layers: LayerSet::contiguous(0..layers),
                kind: Kind::Paged { window: None },
            }],
        },
        adapters,
        input_override_width: None,
        stage_input_width: None,
    }
}

/// One launch of `root` over a call's `input`, its layers' cache `blocks` and their `slots`,
/// writing the selected rows' outputs into `place`, which it returns once the device accepted the
/// launch.
fn submit<'i, 'a, 'b, R, L>(
    device: &mut Device,
    root: &R,
    input: &'i mut launch::Input<'a, R::Size>,
    (blocks, slots): (&'b mut Blocks<KvHeads, Head>, Vec<L>),
    place: R::Place,
) -> io::Result<(R::Place, Completion)>
where
    R: Root + DeviceSend,
    R::LayerStates<L>: TryFrom<Vec<L>> + DeviceSend,
    for<'s> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<'s, R::Size, launch::Stack<'b, R::LayerStates<L>>, R::Place>,
            Output = (),
        >,
{
    let slots: R::LayerStates<L> = slots.try_into().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "decoder root layer state type does not match its layer count",
        )
    })?;
    let hidden = DeviceOutput::alloc(device).map_err(io::Error::other)?;
    let mut places = (((hidden, (blocks, slots)), ()), place);
    let state: launch::State<'_, R::Size, launch::Stack<'_, R::LayerStates<L>>, R::Place> =
        &mut places;
    let completion = match R::CHIPS {
        1 => Completion::new(
            launch(forward, (&mut *device, root, (), state, input))
                .output(&mut ())
                .submit()
                .accepted()
                .map_err(io::Error::other)?,
        ),
        2 => Completion::new(
            launch(forward_two, (&mut *device, root, (), state, input))
                .output(&mut ())
                .submit()
                .accepted()
                .map_err(io::Error::other)?,
        ),
        4 => Completion::new(
            launch(forward_four, (&mut *device, root, (), state, input))
                .output(&mut ())
                .submit()
                .accepted()
                .map_err(io::Error::other)?,
        ),
        chips => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("decoder has no compiled launch entry for {chips} chips"),
            ));
        }
    };
    Ok((places.1, completion))
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_models::models::decoder::attention::qwen3;
    use furiosa_opt_std::prelude::Topology;

    /// A launch of Qwen3-4B admits and plans a call past the 40960 positions a Qwen3 checkpoint
    /// declares, up to the context its size is compiled for: decode rows and a prompt that end at
    /// its last position, under a fixed tiling as many as the launch admits.
    #[test]
    fn launches_plan_the_compiled_context() -> io::Result<()> {
        type S = qwen3::Size<"4B">;
        let device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
        // A request of `rows` rows ending at position `end`: its history reads block 0, and its
        // rows write their own blocks from `first`.
        let request = |rows: usize, end: usize, first: usize| -> io::Result<Request> {
            let cached = end - rows;
            let blocks = (0..end.div_ceil(Block::SIZE))
                .map(|at| (at.checked_sub(cached / Block::SIZE)).map_or(0, |own| first + own))
                .map(|block| block as u32)
                .collect();
            let ids = HbmBuffer::alloc(&device, rows * Rows::<i32, m![1]>::bytes())
                .map_err(io::Error::other)?;
            Ok(Request {
                rows: vec![blocks],
                cached,
                tokens: Rows::new(&ids, 0..rows)?,
                keep: Keep::Last,
                adapter: None,
                positions: None,
                mask: None,
                overrides: Vec::new(),
            })
        };
        for tiling in [Tiling::Adaptive, Tiling::Fixed] {
            let limits = limits::<S>(S::LAYERS, 0, tiling);
            let context = limits.window;
            assert!(context > 40960, "{tiling:?}: {context} positions");
            // The rows every row of which the items hold over the whole context.
            let rows = limits.rows.min(<S as Decode>::Rows::SIZE);
            let cache = Cache::new(&device, &limits.cache, 2 + rows)?;
            let mut requests = vec![request(rows / 2, context, 0)?];
            for row in 0..rows / 2 {
                requests.push(request(1, context, 2 + row)?);
            }
            let batch = Batch::<Infallible>::new(&requests, &limits, &cache, &[])?;
            batch.operands::<
                launch::Capacity<S>,
                <S as Decode>::Reach,
                <S as Decode>::Sequences,
                KvHeads,
                <S as Geometry>::Groups,
                Head,
                launch::Waves<S>,
                <S as Decode>::Windows,
            >(0, tiling)?;
        }
        Ok(())
    }
}
