//! Serve a decoder: each request appends tokens to one sequence in the cache, and a call of several
//! requests returns the rows they keep once the device accepted its launches.
//!
//! - Row `i` of a request is position `p = cached + i`; it writes slot `rows[0][p / B] * B + p % B`
//!   of the paged cache group and attends to `p + 1` positions, where `B` is the group's block of
//!   tokens.
//! - `Batch::new` validates a call's requests and plans its operands, and nothing else validates
//!   them; a request the decoder cannot serve is refused there as unsupported.
//! - A call borrows the views its decoder keeps of the `Cache`; it reads no token ID on the host.
//! - A frontend serves every decoder as a `Served`, one object whatever its model: a call returns
//!   the kept rows as an `HbmTensor` of their dtype.
//! - A decoder serves requests as an `Instance`, with the tiling its load chose for its rows'
//!   attention: under `Tiling::Fixed` a row's values do not depend on the other rows of its calls.
//! - A call may run its requests with LoRA adapters: the caller's list of them, which a request
//!   names an adapter of by its index (`adapter`); the batch keeps the list it checked.
//! - A `Root` of the decoder family's catalog is a decoder of one launch a call: the host plans
//!   the rows' positions, cache slots, attention work and selected rows, and the launch writes the
//!   selected rows' outputs in kept order.

mod adapters;
mod batch;
mod cache;
mod catalog;
pub mod frontend;
pub(crate) use catalog::CatalogDecoder;
pub use catalog::{Adapting, Place, Root};

use crate::{AsyncModule, Checkpoint, Completion, Load, LoadError, Submission, forward};
pub use adapters::{Adapter, Binding, Loader, SLOTS};
pub use batch::{Batch, GroupOperands, Rows, Staged, StagedGroup, Table};
pub use cache::{Cache, CacheSpec, FullHistoryPagedCache, Group, Kind, Pool};
use furiosa_opt_models::Module;
use furiosa_opt_models::load::Context as LoadContext;
use furiosa_opt_models::models::Implements;
use furiosa_opt_models::models::decoder::attention::qwen3::{LmHead, fp8};
use furiosa_opt_models::models::decoder::attention::{
    ForCausalLM, ForSequenceClassification, Geometry, Head, KvHeads, llama,
};
use furiosa_opt_models::models::decoder::form;
use furiosa_opt_models::models::decoder::launch;
use furiosa_opt_models::modules::attention::key_value;
use furiosa_opt_models::modules::language::{Classifier, Selected};
use furiosa_opt_models::modules::lora::{self, Rank, States};
use furiosa_opt_models::ops::attention::full::paged::{Tiling, chunks::Masks};
use furiosa_opt_models::ops::index::table::BlockIndex;
use furiosa_opt_models::ops::linear::affine::Columns;
use furiosa_opt_models::specialize::attention::Decode;
use furiosa_opt_models::tensor::cache::{Block, Blocks};
use furiosa_opt_models::tensor::memory::{Dtype, Hbm, alias, dtype};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{DeviceOutput, HbmBuffer};
use std::convert::Infallible;
use std::io;
use std::marker::PhantomData;
use std::pin::Pin;

fn config_error(error: io::Error) -> LoadError {
    let (name, reason) = ("config.json".into(), error.to_string());
    match error.kind() {
        io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
        _ => LoadError::InvalidData { name, reason },
    }
}

/// Block table capacity for calls of `R` rows across `W` context windows.
#[derive(Clone, Debug)]
struct Tables<R, W>(PhantomData<fn() -> (R, W)>);

impl<R: AxisName, W: AxisName> AxisName for Tables<R, W> {
    const NAME: Ident = Ident::new("Tables");
    const SIZE: usize = R::SIZE * W::SIZE * BlockIndex::SIZE;
}

/// One sequence chunk: `tokens` appended after the `cached` positions already in the cache.
pub struct Request {
    /// The sequence's block IDs, a list for each cache group; block `j` of a paged group's list
    /// holds positions `j * B..(j + 1) * B`.
    pub rows: Vec<Vec<u32>>,
    /// Positions already in the cache.
    pub cached: usize,
    /// I32 token IDs, one a row, each below the vocabulary; nothing checks the values.
    pub tokens: Rows<i32, m![1]>,
    /// The appended rows the call returns.
    pub keep: Keep,
    /// The index, in the call's list of adapters, of the adapter the appended rows run with.
    pub adapter: Option<usize>,
    /// I32 positions `[R, n]` of the `n` appended rows, R-major, where `R` is 1 or 3 for rotary
    /// positions in three sections; `None` is position `cached + i` for row `i`.
    pub positions: Option<HbmBuffer>,
    /// `[n, n]` bytes, row-major: whether appended row `i` sees appended row `j`; every row sees
    /// the cached positions. `None` is causal.
    pub mask: Option<HbmBuffer>,
    /// Same-device BF16 hidden rows replacing embeddings at offsets within the appended tokens.
    pub overrides: Vec<(usize, HbmTensor)>,
}

impl Clone for Request {
    fn clone(&self) -> Self {
        let alias = |buffer: &HbmBuffer| {
            (buffer.alias(..)).unwrap_or_else(|_| unreachable!("a buffer aliases itself"))
        };
        Self {
            rows: self.rows.clone(),
            cached: self.cached,
            tokens: self.tokens.clone(),
            keep: self.keep,
            adapter: self.adapter,
            positions: self.positions.as_ref().map(alias),
            mask: self.mask.as_ref().map(alias),
            overrides: self
                .overrides
                .iter()
                .map(|(offset, rows)| {
                    (
                        *offset,
                        HbmTensor {
                            buffer: alias(&rows.buffer),
                            shape: rows.shape.clone(),
                            dtype: rows.dtype,
                        },
                    )
                })
                .collect(),
        }
    }
}

/// The appended rows a call returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// None of them.
    None,
    /// The last one.
    Last,
    /// All of them, in position order.
    All,
    /// Rows `a..b` of them, in position order.
    Range(usize, usize),
}

/// What one call of a decoder may hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Positions a request reaches at most: the context the decoder attends.
    pub window: usize,
    /// Rows of a call, across its requests.
    pub rows: usize,
    /// Multi-row requests per call when adaptive tiling uses separate prompt slots.
    pub prompt_slots: Option<usize>,
    /// The cache the calls read.
    pub cache: CacheSpec,
    /// Adapters a call runs at most; none for a decoder whose projections take no adapter terms.
    pub adapters: usize,
    /// Hidden width required by precomputed embedding rows; `None` refuses input overrides.
    pub input_override_width: Option<usize>,
}

/// What a call returns of each kept row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// Its greedy token ID.
    Tokens,
    /// Its hidden values.
    Hidden,
    /// Its scores.
    Scores,
}

/// The rows a call returns, their element type erased: `shape` is `[rows]` for one-element rows,
/// else `[rows, width]`, of `dtype` elements.
pub struct HbmTensor {
    pub buffer: HbmBuffer,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

/// Rows of `T` elements as a tensor of `T`'s dtype; refuses a scalar no dtype stores.
impl<T: Scalar, Row: M> TryFrom<Rows<T, Row>> for HbmTensor {
    type Error = io::Error;

    fn try_from(rows: Rows<T, Row>) -> io::Result<Self> {
        let shape = match Row::SIZE {
            1 => vec![rows.len()],
            width => vec![rows.len(), width],
        };
        Ok(Self {
            buffer: rows.into_buffer(),
            shape,
            dtype: dtype::<T>()?,
        })
    }
}

/// A decoder root a frontend serves: what its calls hold and return, the views it keeps of its
/// cache, the adapters its calls run with, and the launches of one call; an `Instance` of it
/// serves requests on a cache, with adapters or without, as an `AsyncModule`.
pub trait Decoder: Send + Sync {
    /// What a call returns of each kept row.
    const OUTPUT: Output;

    /// Width of each returned row, when the implementation has a static row width.
    const OUTPUT_WIDTH: Option<usize> = None;

    /// Adapters a call runs at most, which its limits hold: none for a decoder whose projections
    /// take no adapter terms.
    const ADAPTERS: usize = 0;

    /// What a call returns: the kept rows' token IDs, hidden values or scores.
    type Output: TryInto<HbmTensor, Error = io::Error>;
    /// The views a call borrows of a cache's layers.
    type Layers: Send + 'static;
    /// An adapter a call may run its requests with: a LoRA checkpoint loaded as the decoder's
    /// adapter tree, or `Infallible` for a decoder that runs none.
    type Adapter: Send + Sync + 'static;

    /// What one call holds when its rows' attention is tiled as `tiling` says.
    fn limits(&self, tiling: Tiling) -> Limits;

    /// Views of `storage`, the layers of a cache allocated for this decoder.
    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers>;

    /// `checkpoint`, a PEFT LoRA checkpoint, loaded onto `device` as an adapter of this decoder;
    /// refused for a decoder that runs none.
    fn adapter(_: &Checkpoint, _: &mut Device) -> Result<Self::Adapter, LoadError> {
        Err(LoadError::Unsupported {
            name: "adapters".into(),
            reason: "the decoder's projections take no adapter".into(),
        })
    }

    /// Launches the call `batch` plans on `layers`, with the adapters it binds, its rows'
    /// attention tiled as `tiling` says, returning once the device accepted them.
    fn call(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<Self::Output>> + Send {
        async move {
            self.call_tracked(device, layers, batch, tiling)
                .await
                .map(|submission| submission.output)
        }
    }

    /// Launches a tracked call. Implementations added before this method remain source-compatible
    /// and continue to serve legacy callers; managed serving refuses them until they retain their
    /// accepted-work completion here.
    fn call_tracked(
        &self,
        _device: &mut Device,
        _layers: &mut Self::Layers,
        _batch: Batch<'_, Self::Adapter>,
        _tiling: Tiling,
    ) -> impl Future<Output = io::Result<Submission<Self::Output>>> + Send {
        async {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "decoder does not expose tracked submissions",
            ))
        }
    }
}

/// A decoder and the tiling its load chose for its calls: the instance serves requests as that
/// tiling says, so no caller passes one.
pub struct Instance<D> {
    decoder: D,
    tiling: Tiling,
}

impl<D> Instance<D> {
    pub fn new(decoder: D, tiling: Tiling) -> Self {
        Self { decoder, tiling }
    }

    pub fn decoder(&self) -> &D {
        &self.decoder
    }
}

/// Appends each request's tokens to the cache and returns the rows it keeps, by request and then
/// position, once the device accepted the launches tiled as the instance says; an invalid request
/// fails before any launch.
impl<'r, 'c, D: Decoder> AsyncModule<&'r [Request], (), &'c Cache> for Instance<D> {
    type Output = D::Output;

    async fn forward(
        &self,
        device: &mut Device,
        (): (),
        cache: &'c Cache,
        requests: &'r [Request],
    ) -> io::Result<D::Output> {
        let adapters: &[Option<&D::Adapter>] = &[];
        AsyncModule::forward(self, device, (), (cache, adapters), requests).await
    }
}

/// As the call of the requests alone, which runs them with the adapters of `adapters`, the
/// caller's list of them: a request names its adapter by its index there.
impl<'r, 'c, 'l, 'a, D: Decoder>
    AsyncModule<&'r [Request], (), (&'c Cache, &'l [Option<&'a D::Adapter>])> for Instance<D>
{
    type Output = D::Output;

    async fn forward(
        &self,
        device: &mut Device,
        (): (),
        (cache, adapters): (&'c Cache, &'l [Option<&'a D::Adapter>]),
        requests: &'r [Request],
    ) -> io::Result<D::Output> {
        let limits = Decoder::limits(&self.decoder, self.tiling);
        if requests.iter().any(|request| !request.overrides.is_empty())
            && limits.input_override_width.is_none()
        {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "decoder does not accept input override rows",
            ));
        }
        let batch = Batch::new(requests, &limits, cache, adapters)?;
        let mut layers = cache.lend(D::layers)?;
        self.decoder
            .call(device, &mut layers, batch, self.tiling)
            .await
    }
}

/// A decoder as a frontend serves it, one object whatever its model: what its calls hold and
/// return, its adapters, and a call that returns the kept rows as an `HbmTensor`.
pub trait Served: Send + Sync {
    fn limits(&self) -> Limits;

    /// Number of physical chip ranks this loaded decoder's buffers span.
    fn chips(&self) -> usize {
        1
    }

    /// What a call returns of each kept row.
    fn output(&self) -> Output;

    /// Width of each output row, when the implementation has a static row width.
    fn output_width(&self) -> Option<usize> {
        None
    }

    /// Whether requests may replace token embeddings with typed BF16 rows.
    fn supports_input_overrides(&self) -> bool {
        self.limits().input_override_width.is_some()
    }

    /// How the decoder loads the adapters its calls run with; none for a decoder that runs none.
    fn adapters(&self) -> Option<Loader>;

    /// Appends each request's tokens to `cache` and returns the rows it keeps, by request and then
    /// position, once the device accepted the launches; a request with an `adapter` runs with that
    /// slot of `adapters`. An invalid request, or an adapter of another model, fails before any
    /// launch.
    fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        cache: &'a Cache,
        requests: &'a [Request],
        adapters: &'a [Option<&'a Adapter>],
    ) -> Pin<Box<dyn Future<Output = io::Result<HbmTensor>> + Send + 'a>>;

    /// Submit a call and return its accepted-work completion. Callers retain request buffers,
    /// cache pages and the served model until `completion.ended()` resolves. Legacy third-party
    /// implementations remain source-compatible but must override this method for managed serve.
    fn forward_tracked<'a>(
        &'a self,
        _device: &'a mut Device,
        _cache: &'a Cache,
        _requests: &'a [Request],
        _adapters: &'a [Option<&'a Adapter>],
    ) -> Pin<Box<dyn Future<Output = io::Result<Submission<HbmTensor>>> + Send + 'a>> {
        Box::pin(async {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "decoder does not expose tracked submissions",
            ))
        })
    }

    /// Validate and submit an ordered set of model-limited request chunks as one tracked operation.
    /// Implementations may validate all chunks before the first launch; the compatibility default
    /// submits them in order and drains accepted work before returning a later launch error.
    fn forward_chunks_tracked<'a>(
        &'a self,
        device: &'a mut Device,
        cache: &'a Cache,
        chunks: &'a [&'a [Request]],
        adapters: &'a [Option<&'a Adapter>],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Submission<HbmTensor>>>> + Send + 'a>> {
        Box::pin(async move {
            let mut submissions = Vec::with_capacity(chunks.len());
            for requests in chunks {
                match self
                    .forward_tracked(device, cache, requests, adapters)
                    .await
                {
                    Ok(submission) => submissions.push(submission),
                    Err(error) => {
                        return Err(
                            drain_after_failure(&submissions, error, "chunk submission failed")
                                .await,
                        );
                    }
                }
            }
            Ok(submissions)
        })
    }
}

/// End every accepted chunk and return the first completion failure, if any.
async fn drain_accepted<T>(
    submissions: &[Submission<T>],
) -> Option<crate::residency::CompletionError> {
    let mut failure = None;
    for submission in submissions {
        if let Err(error) = submission.completion.ended().await
            && failure.is_none()
        {
            failure = Some(error);
        }
    }
    failure
}

async fn drain_after_failure<T>(
    submissions: &[Submission<T>],
    error: io::Error,
    context: &str,
) -> io::Error {
    match drain_accepted(submissions).await {
        Some(drain_error) => io::Error::new(
            error.kind(),
            format!("{context}: {error}; accepted work failed while draining: {drain_error}"),
        ),
        None => error,
    }
}

#[cfg(test)]
mod completion_tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::task::Poll;

    struct CacheLoan(Arc<AtomicBool>);

    impl Drop for CacheLoan {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    #[test]
    fn drains_first_chunk_and_releases_its_loan_after_later_failure() {
        let released = Arc::new(AtomicBool::new(false));
        let polls = Arc::new(AtomicUsize::new(0));
        let (loan, count) = (released.clone(), polls.clone());
        let completion = Completion::new(std::future::poll_fn(move |context| {
            assert!(!loan.load(Ordering::Acquire));
            if count.fetch_add(1, Ordering::AcqRel) == 0 {
                context.waker().wake_by_ref();
                Poll::Pending
            } else {
                Poll::Ready(Ok(()))
            }
        }))
        .retain(CacheLoan(released.clone()));
        let first = Submission::new((), completion);
        let later_error = io::Error::new(io::ErrorKind::InvalidInput, "second chunk refused");
        let result = crate::residency::block_on(drain_after_failure(
            &[first],
            later_error,
            "decoder chunk submission failed",
        ));
        assert_eq!(result.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(result.to_string(), "second chunk refused");
        assert_eq!(polls.load(Ordering::Acquire), 2);
        assert!(released.load(Ordering::Acquire));
    }
}

/// Convert a decoder's typed output while keeping its accepted completion available on failure.
fn into_hbm_submission<O>(
    submission: Submission<O>,
) -> Result<Submission<HbmTensor>, (io::Error, crate::Completion)>
where
    O: TryInto<HbmTensor, Error = io::Error>,
{
    let Submission { output, completion } = submission;
    match output.try_into() {
        Ok(output) => Ok(Submission::new(output, completion)),
        Err(error) => Err((error, completion)),
    }
}

/// Submit and erase one typed output before any later await can retain its model-specific type.
async fn submit_chunk<D: Decoder>(
    decoder: &D,
    device: &mut Device,
    layers: &mut D::Layers,
    batch: Batch<'_, D::Adapter>,
    tiling: Tiling,
) -> io::Result<Submission<HbmTensor>> {
    let result = {
        match decoder.call_tracked(device, layers, batch, tiling).await {
            Ok(submission) => into_hbm_submission(submission)
                .map_err(|(error, completion)| (error, Some(completion))),
            Err(error) => Err((error, None)),
        }
    };
    match result {
        Ok(submission) => release_empty_output(device, submission).await,
        Err((error, Some(completion))) => Err(drain_completion_after(error, completion).await),
        Err((error, None)) => Err(error),
    }
}

/// Finish an unobserved chunk before another chunk can retain its full-size output allocation.
/// A zero-length view still owns the launch's backing allocation; replace it with empty storage
/// only after completion. Useful output rows retain their asynchronous completion contract.
async fn release_empty_output(
    device: &mut Device,
    submission: Submission<HbmTensor>,
) -> io::Result<Submission<HbmTensor>> {
    if submission.output.shape.first() != Some(&0) {
        return Ok(submission);
    }
    let Submission {
        output: HbmTensor {
            buffer,
            shape,
            dtype,
        },
        completion,
    } = submission;
    completion.ended().await.map_err(io::Error::other)?;
    drop(buffer);
    let buffer = HbmBuffer::alloc(device, 0).map_err(io::Error::other)?;
    Ok(Submission::new(
        HbmTensor {
            buffer,
            shape,
            dtype,
        },
        completion,
    ))
}

/// Drain work accepted before a later output conversion failed, preserving both failures.
async fn drain_completion_after(error: io::Error, completion: Completion) -> io::Error {
    match completion.ended().await {
        Ok(()) => error,
        Err(completion_error) => io::Error::new(
            error.kind(),
            format!(
                "{error}; accepted decoder work also failed while draining: {completion_error}"
            ),
        ),
    }
}

/// An instance serves as itself, its call's rows erased to their dtype and its adapters to
/// `Adapter`s.
impl<D: Decoder> Served for Instance<D> {
    fn limits(&self) -> Limits {
        Decoder::limits(&self.decoder, self.tiling)
    }

    fn chips(&self) -> usize {
        1
    }

    fn output(&self) -> Output {
        D::OUTPUT
    }

    fn output_width(&self) -> Option<usize> {
        D::OUTPUT_WIDTH
    }

    fn supports_input_overrides(&self) -> bool {
        self.limits().input_override_width.is_some()
    }

    fn adapters(&self) -> Option<Loader> {
        let load: Loader = |checkpoint, device| Ok(Adapter::new(D::adapter(checkpoint, device)?));
        (D::ADAPTERS > 0).then_some(load)
    }

    fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        cache: &'a Cache,
        requests: &'a [Request],
        adapters: &'a [Option<&'a Adapter>],
    ) -> Pin<Box<dyn Future<Output = io::Result<HbmTensor>> + Send + 'a>> {
        Box::pin(async move {
            let limits = Decoder::limits(&self.decoder, self.tiling);
            if requests.iter().any(|request| !request.overrides.is_empty())
                && limits.input_override_width.is_none()
            {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "decoder does not accept input override rows",
                ));
            }
            let adapters = (adapters.iter())
                .map(|adapter| adapter.map(Adapter::of::<D::Adapter>).transpose())
                .collect::<io::Result<Vec<_>>>()?;
            let call = (cache, &adapters[..]);
            let rows = AsyncModule::forward(self, device, (), call, requests).await?;
            rows.try_into()
        })
    }

    fn forward_tracked<'a>(
        &'a self,
        device: &'a mut Device,
        cache: &'a Cache,
        requests: &'a [Request],
        adapters: &'a [Option<&'a Adapter>],
    ) -> Pin<Box<dyn Future<Output = io::Result<Submission<HbmTensor>>> + Send + 'a>> {
        Box::pin(async move {
            let limits = Decoder::limits(&self.decoder, self.tiling);
            if requests.iter().any(|request| !request.overrides.is_empty())
                && limits.input_override_width.is_none()
            {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "decoder does not accept input override rows",
                ));
            }
            let adapters = (adapters.iter())
                .map(|adapter| adapter.map(Adapter::of::<D::Adapter>).transpose())
                .collect::<io::Result<Vec<_>>>()?;
            let batch = Batch::new(requests, &limits, cache, &adapters)?;
            let mut layers = cache.lend(D::layers)?;
            let submission = self
                .decoder
                .call_tracked(device, &mut layers, batch, self.tiling)
                .await?;
            match into_hbm_submission(submission) {
                Ok(submission) => release_empty_output(device, submission).await,
                Err((error, completion)) => Err(drain_completion_after(error, completion).await),
            }
        })
    }

    fn forward_chunks_tracked<'a>(
        &'a self,
        device: &'a mut Device,
        cache: &'a Cache,
        chunks: &'a [&'a [Request]],
        adapters: &'a [Option<&'a Adapter>],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Submission<HbmTensor>>>> + Send + 'a>> {
        Box::pin(async move {
            let limits = Decoder::limits(&self.decoder, self.tiling);
            if chunks
                .iter()
                .flat_map(|chunk| chunk.iter())
                .any(|request| !request.overrides.is_empty())
                && limits.input_override_width.is_none()
            {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "decoder does not accept input override rows",
                ));
            }
            let adapters = (adapters.iter())
                .map(|adapter| adapter.map(Adapter::of::<D::Adapter>).transpose())
                .collect::<io::Result<Vec<_>>>()?;
            let batches = chunks
                .iter()
                .map(|requests| Batch::new(requests, &limits, cache, &adapters))
                .collect::<io::Result<Vec<_>>>()?;
            let mut layers = cache.lend(D::layers)?;
            let mut submissions = Vec::with_capacity(batches.len());
            for batch in batches {
                let submission = match submit_chunk(
                    &self.decoder,
                    device,
                    &mut layers,
                    batch,
                    self.tiling,
                )
                .await
                {
                    Ok(submission) => submission,
                    Err(error) => {
                        return Err(drain_after_failure(
                            &submissions,
                            error,
                            "decoder chunk submission failed",
                        )
                        .await);
                    }
                };
                submissions.push(submission);
            }
            Ok(submissions)
        })
    }
}
