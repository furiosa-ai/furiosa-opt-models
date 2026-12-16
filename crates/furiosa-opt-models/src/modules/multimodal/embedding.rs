//! Media embeddings merged into token embeddings at the spans the caller supplies.

use crate::Module;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::{embedding::Reorder, index::scatter::Store, normalization::Spread};
use crate::tensor::memory::alias;
use crate::tensor::parallel::Chip;
use crate::{Op, tensor::live::Live};
use furiosa_opt_std::prelude::*;
use std::{io, marker::PhantomData, ops::Range};

/// Encodes and projects media, then merges its selected features into token embeddings.
#[derive(Clone, DeviceSend)]
pub struct InputEmbedding<Tokens, Encoder, Project, Merge> {
    pub tokens: Tokens,
    pub encoder: Encoder,
    pub projector: Project,
    pub merge: Merge,
}

/// Pre-encoded media feature rows paired with the token positions they replace.
///
/// `FeatureRows` owns aliases of one-row BF16 tensors. The source buffer must already be on the
/// decoder's device and contain `count` contiguous rows of `Hidden` values.
pub struct FeatureRows<Hidden: AxisName> {
    token_rows: usize,
    rows: Vec<(usize, HbmTensor<bf16, m![1], m![1, Hidden]>)>,
    hidden: PhantomData<Hidden>,
}

impl<Hidden: AxisName> FeatureRows<Hidden> {
    /// Create an empty override set for an input with `token_rows` rows.
    pub fn new(token_rows: usize) -> Self {
        Self {
            token_rows,
            rows: Vec::new(),
            hidden: PhantomData,
        }
    }

    /// Add the feature rows in `token_rows` from `buffer`.
    ///
    /// The buffer must contain exactly one BF16 hidden row for each token in the range. Empty,
    /// reversed, out-of-input and overlapping token ranges are refused.
    pub fn push(&mut self, token_rows: Range<usize>, buffer: &HbmBuffer) -> io::Result<()> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        if token_rows.start >= token_rows.end {
            return Err(invalid("media feature span has no rows"));
        }
        let count = token_rows.end - token_rows.start;
        let row_bytes = Hidden::SIZE
            .checked_mul(size_of::<bf16>())
            .ok_or_else(|| invalid("media feature row size overflows"))?;
        if row_bytes == 0 {
            return Err(invalid("media feature rows have zero hidden width"));
        }
        let span_bytes = count
            .checked_mul(row_bytes)
            .ok_or_else(|| invalid("media feature span size overflows"))?;
        if buffer.size() != span_bytes {
            return Err(invalid("media feature buffer does not match its row count"));
        }
        if token_rows.end > self.token_rows {
            return Err(invalid("media feature rows exceed the decoder input"));
        }
        if self
            .rows
            .iter()
            .any(|(at, _)| token_rows.start <= *at && *at < token_rows.end)
        {
            return Err(invalid("media feature token rows overlap"));
        }
        let mut rows = Vec::with_capacity(count);
        for row in 0..count {
            let start = row
                .checked_mul(row_bytes)
                .ok_or_else(|| invalid("media feature row offset overflows"))?;
            let source = alias(buffer, start..start + row_bytes)?;
            rows.push((token_rows.start + row, source));
        }
        self.rows.extend(rows);
        self.rows.sort_unstable_by_key(|(at, _)| *at);
        Ok(())
    }

    /// Number of token rows this collection replaces.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether this collection has no replacement rows.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

impl<Hidden: AxisName> furiosa_opt_std::runtime::DeviceSend for FeatureRows<Hidden> {
    fn arguments<'a>(
        &'a self,
        access: furiosa_opt_std::runtime::Access,
        bind: &mut furiosa_opt_std::runtime::Bind<'a, '_>,
    ) -> Result<(), furiosa_opt_std::Error> {
        for (_, row) in &self.rows {
            furiosa_opt_std::runtime::DeviceSend::arguments(row, access, bind)?;
        }
        Ok(())
    }
}

/// Replace token embeddings with caller-supplied rows at their declared token offsets.
#[derive(DeviceSend)]
pub struct ReplaceRows<Hidden>(PhantomData<Hidden>);

impl<Hidden> Default for ReplaceRows<Hidden> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// The merge copies token embeddings to row-major HBM once, applies all media rows, then returns
/// the decoder's feature mapping. The caller validates every offset against the live token range.
impl<'s, 'x, 'y, 'b, Hidden: AxisName, Rows: AxisName, Env: Copy>
    Module<
        (
            &'x Live<Spread<Hidden, Rows>, Rows>,
            &'y FeatureRows<Hidden>,
            &'b (),
        ),
        Env,
        &'s mut (),
    > for ReplaceRows<Hidden>
{
    type Output = Live<Spread<Hidden, Rows>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &'s mut (),
        (tokens, features, _): (
            &'x Live<Spread<Hidden, Rows>, Rows>,
            &'y FeatureRows<Hidden>,
            &'b (),
        ),
    ) -> Self::Output {
        let live = tokens.with(());
        let mut rows = Op::forward(&Store, &mut *device, (tokens.value(), live));
        for (offset, feature) in &features.rows {
            feature.view().to_hbm_view(
                &mut device.tdma,
                rows.view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Hidden]>(*offset),
            );
        }
        Op::forward(&Reorder::<Hidden>::default(), device, (&rows, live))
    }
}

/// Merge pre-encoded features into the one-token embedding used by incremental decode.
impl<'s, 'x, 'y, 'b, Hidden: AxisName, Env: Copy>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![Hidden]>,
            &'y FeatureRows<Hidden>,
            &'b (),
        ),
        Env,
        &'s mut (),
    > for ReplaceRows<Hidden>
{
    type Output = HbmTensor<bf16, Chip, m![Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &'s mut (),
        (tokens, features, _): (
            &'x HbmTensor<bf16, Chip, m![Hidden]>,
            &'y FeatureRows<Hidden>,
            &'b (),
        ),
    ) -> Self::Output {
        assert_eq!(
            features.token_rows, 1,
            "single-token feature rows need one input row"
        );
        assert!(
            features.rows.iter().all(|(row, _)| *row == 0),
            "single-token feature rows can replace only token row zero"
        );
        assert!(
            features.rows.len() <= 1,
            "single-token embedding accepts at most one feature row"
        );

        let mut output = tokens.to_hbm(&mut device.tdma);
        if let Some((_, feature)) = features.rows.first() {
            let feature = unsafe { feature.view().reshape::<Chip, m![Hidden]>() };
            feature.to_hbm_view(&mut device.tdma, output.view_mut());
        }
        output
    }
}

/// Pre-encoded-only input embeddings load just their token table; their encoder and projector
/// slots are empty and their merge op has no checkpoint parameters.
impl<'a, Tokens, Merge> Load<&'a Checkpoint> for InputEmbedding<Tokens, (), (), Merge>
where
    Tokens: Load<&'a Checkpoint>,
    Merge: Default,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let tokens = context.checkpoint(from, |cx| {
            cx.field("tokens", "", |cx| Tokens::load(cx, from))
        })?;
        Ok(Self {
            tokens,
            encoder: (),
            projector: (),
            merge: Merge::default(),
        })
    }
}

/// The encoder is a tower of its own, with an empty env; the state holds the tokens', the
/// encoder's, the projector's and the merge's slots, which every image's pass reuses.
impl<
    's,
    K,
    I,
    S,
    X,
    F,
    Y,
    TokenState,
    EncoderState,
    ProjectorState,
    MergeState,
    Tokens,
    Encoder,
    Project,
    Merge,
    const N: usize,
    Env: Copy,
> Module<(K, &mut [(I, S); N]), Env, &'s mut (TokenState, EncoderState, ProjectorState, MergeState)>
    for InputEmbedding<Tokens, Encoder, Project, Merge>
where
    Tokens: Module<K, Env, &'s mut TokenState, Output = X>,
    Encoder: for<'i, 't> Module<&'i mut I, (), &'t mut EncoderState, Output = F>,
    Project: for<'x, 't> Module<&'x F, Env, &'t mut ProjectorState, Output = Y>,
    Merge: for<'x, 'y, 'b, 't> Module<(&'x X, &'y Y, &'b S), Env, &'t mut MergeState, Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (tokens_state, encoder, projector, merge): &'s mut (
            TokenState,
            EncoderState,
            ProjectorState,
            MergeState,
        ),
        (tokens, images): (K, &mut [(I, S); N]),
    ) -> X {
        let mut hidden = self.tokens.forward(&mut *device, env, tokens_state, tokens);
        if N > 0 {
            #[expect(
                clippy::needless_range_loop,
                reason = "device unrolling requires indexed loops"
            )]
            #[unroll]
            for index in 0..N {
                let (image, selection) = &mut images[index];
                let features = self.encoder.forward(&mut *device, (), &mut *encoder, image);
                let features =
                    self.projector
                        .forward(&mut *device, env, &mut *projector, &features);
                hidden = self.merge.forward(
                    &mut *device,
                    env,
                    &mut *merge,
                    (&hidden, &features, &*selection),
                );
            }
        }
        hidden
    }
}

/// Encoded features skip the encoder and the projector; their slots are unused.
impl<
    's,
    K,
    Y,
    S,
    X,
    TokenState,
    EncoderState,
    ProjectorState,
    MergeState,
    Tokens,
    Encoder,
    Project,
    Merge,
    const N: usize,
    Env: Copy,
> Module<(K, &[(Y, S); N]), Env, &'s mut (TokenState, EncoderState, ProjectorState, MergeState)>
    for InputEmbedding<Tokens, Encoder, Project, Merge>
where
    Tokens: Module<K, Env, &'s mut TokenState, Output = X>,
    Merge: for<'x, 'y, 'b, 't> Module<(&'x X, &'y Y, &'b S), Env, &'t mut MergeState, Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (tokens_state, _, _, merge): &'s mut (TokenState, EncoderState, ProjectorState, MergeState),
        (tokens, features): (K, &[(Y, S); N]),
    ) -> X {
        let mut hidden = self.tokens.forward(&mut *device, env, tokens_state, tokens);
        if N > 0 {
            #[expect(
                clippy::needless_range_loop,
                reason = "device unrolling requires indexed loops"
            )]
            #[unroll]
            for index in 0..N {
                let (features, selection) = &features[index];
                hidden = self.merge.forward(
                    &mut *device,
                    env,
                    &mut *merge,
                    (&hidden, features, selection),
                );
            }
        }
        hidden
    }
}

/// Replace token embeddings with an arbitrary number of already encoded feature spans.
///
/// Each pair contains the model-width feature rows and the model-specific selection that maps
/// those rows onto token positions. The caller owns media preprocessing and encoding; this
/// boundary only applies the model's merge operation, in input order.
impl<
    's,
    K,
    Y,
    S,
    X,
    TokenState,
    MergeState,
    EncoderState,
    ProjectorState,
    Tokens,
    Encoder,
    Project,
    Merge,
    Env: Copy,
> Module<(K, &[(Y, S)]), Env, &'s mut (TokenState, EncoderState, ProjectorState, MergeState)>
    for InputEmbedding<Tokens, Encoder, Project, Merge>
where
    Tokens: Module<K, Env, &'s mut TokenState, Output = X>,
    Merge: for<'x, 'y, 'selection, 'state> Module<
            (&'x X, &'y Y, &'selection S),
            Env,
            &'state mut MergeState,
            Output = X,
        >,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (tokens, _, _, merge): &'s mut (TokenState, EncoderState, ProjectorState, MergeState),
        (tokens_input, features): (K, &[(Y, S)]),
    ) -> X {
        let mut hidden = self.tokens.forward(&mut *device, env, tokens, tokens_input);
        for (rows, selection) in features {
            hidden = self
                .merge
                .forward(&mut *device, env, merge, (&hidden, rows, selection));
        }
        hidden
    }
}

/// Merges independently embedded tokens and media using caller-supplied spans.
#[derive(DeviceSend)]
pub struct TokenEmbedding<Tokens, Media, Merge> {
    pub tokens: Tokens,
    pub media: Media,
    pub merge: Merge,
}

/// The state holds the token embedding's slot, then the media encoder's.
impl<'s, T, I, S, X, Y, O, TokenState, MediaState, Tokens, Media, Merge, Env: Copy>
    Module<(T, I, S), Env, &'s mut (TokenState, MediaState)>
    for TokenEmbedding<Tokens, Media, Merge>
where
    Tokens: Module<T, Env, &'s mut TokenState, Output = X>,
    Media: Module<I, Env, &'s mut MediaState, Output = Y>,
    Merge: for<'x, 'y, 'd> Module<(&'x X, &'y Y, S), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (token_state, media_state): &'s mut (TokenState, MediaState),
        (tokens, media, spans): (T, I, S),
    ) -> O {
        let tokens = self.tokens.forward(&mut *device, env, token_state, tokens);
        let media = self.media.forward(&mut *device, env, media_state, media);
        self.merge
            .forward(device, env, &mut (), (&tokens, &media, spans))
    }
}

/// Replaces the input with the item a selection picks from another input.
#[derive(DeviceSend)]
pub struct Replace<Selection>(pub Selection);

/// The state is the selection's slot.
impl<X, Y, S, T, Selection, Env: Copy> Module<(&X, &Y, &S), Env, T> for Replace<Selection>
where
    Selection: for<'y, 's> Module<(&'y Y, &'s S), Env, T, Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        state: T,
        (_, source, selection): (&X, &Y, &S),
    ) -> X {
        self.0.forward(device, env, state, (source, selection))
    }
}
