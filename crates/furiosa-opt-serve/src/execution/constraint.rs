use std::sync::Arc;

use llguidance::{
    ParserFactory, TokenParser,
    api::TopLevelGrammar,
    earley::SlicedBiasComputer,
    toktrie::{ApproximateTokEnv, InferenceCapabilities, TokEnv, TokRxInfo, TokTrie},
};

use crate::ServeError;
use crate::types::{GenerationConstraint, JsonSchemaConstraint};

/// Shared tokenizer grammar backend. Frontends keep scheduler policy and own one session per
/// generation choice.
pub(crate) struct ConstraintFactory {
    parser_factory: ParserFactory,
    vocab_size: usize,
    eos_token_ids: Vec<u32>,
}

/// Stateful grammar cursor for one generated sequence.
pub struct ConstraintSession {
    parser: TokenParser,
    vocab_size: usize,
    eos_token_ids: Vec<u32>,
}

impl ConstraintFactory {
    pub(crate) fn new(token_bytes: Vec<Vec<u8>>, eos_token_id: u32) -> Result<Self, ServeError> {
        let vocab_size = token_bytes.len();
        let vocab_size_u32 = u32::try_from(vocab_size).map_err(|_| {
            ServeError::Config("tokenizer vocabulary exceeds the grammar backend limit".into())
        })?;
        if vocab_size == 0 || eos_token_id >= vocab_size_u32 {
            return Err(ServeError::Config(
                "tokenizer grammar metadata has an invalid vocabulary or EOS ID".into(),
            ));
        }
        let info = TokRxInfo::new(vocab_size_u32, eos_token_id);
        let trie = TokTrie::from(&info, &token_bytes);
        let tokenizer_env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut parser_factory = ParserFactory::new(
            &tokenizer_env,
            InferenceCapabilities::default(),
            &SlicedBiasComputer::general_slices(),
        )
        .map_err(|error| ServeError::Config(format!("create grammar tokenizer: {error}")))?;
        parser_factory.quiet();
        Ok(Self {
            parser_factory,
            vocab_size,
            eos_token_ids: vec![eos_token_id],
        })
    }

    pub(crate) fn start(
        &self,
        constraint: &GenerationConstraint,
    ) -> Result<ConstraintSession, ServeError> {
        let grammar = match constraint {
            GenerationConstraint::JsonSchema(schema) => json_schema_grammar(schema),
        };
        let mut parser = self
            .parser_factory
            .create_parser(grammar)
            .map_err(|error| {
                ServeError::InvalidRequest(format!("invalid output constraint: {error}"))
            })?;
        parser.start_without_prompt();
        Ok(ConstraintSession {
            parser,
            vocab_size: self.vocab_size,
            eos_token_ids: self.eos_token_ids.clone(),
        })
    }
}

fn json_schema_grammar(schema: &JsonSchemaConstraint) -> TopLevelGrammar {
    TopLevelGrammar::from_json_schema(schema.schema().clone())
}

impl ConstraintSession {
    /// Return token IDs admitted by the current grammar state.
    pub fn allowed_token_ids(&mut self) -> Result<Vec<u32>, ServeError> {
        let mask = self.parser.compute_mask().map_err(|error| {
            ServeError::Internal(format!("compute output grammar mask: {error}"))
        })?;
        let allowed = (0..self.vocab_size)
            .filter(|&token| mask.is_allowed(token as u32))
            .map(|token| token as u32)
            .collect::<Vec<_>>();
        if allowed.is_empty() {
            return Err(ServeError::Internal(
                "output grammar produced an empty token mask".into(),
            ));
        }
        Ok(allowed)
    }

    /// Advance grammar state with the sampled token; nonzero backtracking is unsupported because
    /// the serving scheduler commits every accepted output token immediately.
    pub fn consume_token(&mut self, token_id: u32) -> Result<(), ServeError> {
        let backtrack = self
            .parser
            .consume_token(token_id)
            .map_err(|error| ServeError::Internal(format!("advance output grammar: {error}")))?;
        if backtrack != 0 {
            return Err(ServeError::Internal(format!(
                "output grammar requested unsupported backtracking of {backtrack} tokens"
            )));
        }
        Ok(())
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }
}
