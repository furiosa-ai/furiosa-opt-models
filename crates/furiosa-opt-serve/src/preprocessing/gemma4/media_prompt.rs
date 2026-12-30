use std::time::Duration;

use super::{
    ChatConversationMessage, ChatMessage, ContentPart, Gemma4MediaProcessor, GenerateInput,
    ImageDetail, InputLimits, MediaInput, MediaTokenIds, Modality, PendingMediaMarker,
    PreparedMediaSegment, PreparedPrompt, ProcessedMedia, Processor, Prompt, ServeError,
    check_prompt_length, decode_h264_mp4, preflight_generation, process_audio, process_audio_bytes,
    process_image, process_image_rgb,
};

struct MediaPromptBuilder<'a> {
    processor: &'a Gemma4MediaProcessor,
    token_ids: MediaTokenIds,
    limits: &'a InputLimits,
    step_row_budget: usize,
    video_frames: usize,
    markers: Vec<PendingMediaMarker>,
}

impl Processor {
    /// Tokenize text and align preprocessed media features with decoder placeholders.
    pub fn prepare_generation(
        &self,
        request: &GenerateInput,
        limits: &InputLimits,
        step_row_budget: usize,
    ) -> Result<PreparedPrompt, ServeError> {
        preflight_generation(request, limits)?;
        let media_digest = request.prompt().media_digest();
        if !prompt_has_media(request.prompt()) {
            let token_ids = check_prompt_length(
                self.encode_prompt(request.prompt(), &request.sampling().chat_template_kwargs)?,
                limits,
            )?;
            if token_ids.is_empty() {
                return Err(ServeError::InvalidRequest(
                    "tokenizer produced an empty prompt".into(),
                ));
            }
            return Ok(PreparedPrompt {
                token_ids,
                media: Vec::new(),
                media_digest,
            });
        }

        let media_processor = self.media_processor.as_ref().ok_or_else(|| {
            ServeError::Unsupported(
                "checkpoint has no native media-conditioned decoder processor".into(),
            )
        })?;
        let token_ids = self.media_token_ids.ok_or_else(|| {
            ServeError::Internal("media tokenizer tokens were not initialized".into())
        })?;
        let mut builder =
            MediaPromptBuilder::new(media_processor, token_ids, limits, step_row_budget)?;
        let (rendered, add_special_tokens) = match request.prompt() {
            Prompt::Media(parts) => (builder.expand_parts(parts)?, true),
            Prompt::Chat(messages) => {
                let messages = builder.expand_chat_messages(messages)?;
                (
                    self.render_chat_template(
                        self.chat_template.as_deref().ok_or_else(|| {
                            ServeError::Unsupported(
                                "checkpoint has no tokenizer chat_template".into(),
                            )
                        })?,
                        &messages,
                        None,
                        None,
                        Some(&request.sampling().chat_template_kwargs),
                    )?,
                    false,
                )
            }
            Prompt::ChatWithTools { messages, tools } => {
                let messages = builder.expand_conversation_messages(messages)?;
                (
                    self.render_chat_template(
                        self.tool_chat_template.as_deref().ok_or_else(|| {
                            ServeError::Unsupported(
                                "checkpoint has no tool-use chat template".into(),
                            )
                        })?,
                        &messages,
                        None,
                        Some(tools),
                        Some(&request.sampling().chat_template_kwargs),
                    )?,
                    false,
                )
            }
            Prompt::Text(_) | Prompt::TokenIds(_) => {
                return Err(ServeError::Internal(
                    "media prompt detection disagreed with prompt content".into(),
                ));
            }
        };
        let (rendered, markers) = builder.materialize(rendered)?;
        let token_ids =
            check_prompt_length(self.encode_text(&rendered, add_special_tokens)?, limits)?;
        if token_ids.is_empty() {
            return Err(ServeError::InvalidRequest(
                "tokenizer produced an empty multimodal prompt".into(),
            ));
        }
        let media = align_media_markers(&token_ids, markers)?;
        Ok(PreparedPrompt {
            token_ids,
            media,
            media_digest,
        })
    }
}

impl<'a> MediaPromptBuilder<'a> {
    fn new(
        processor: &'a Gemma4MediaProcessor,
        token_ids: MediaTokenIds,
        limits: &'a InputLimits,
        step_row_budget: usize,
    ) -> Result<Self, ServeError> {
        if step_row_budget < 3 {
            return Err(ServeError::Unsupported(
                "Gemma4 media generation needs a decoder step budget of at least three rows".into(),
            ));
        }
        Ok(Self {
            processor,
            token_ids,
            limits,
            step_row_budget,
            video_frames: 0,
            markers: Vec::new(),
        })
    }

    fn expand_chat_messages(
        &mut self,
        messages: &[ChatMessage],
    ) -> Result<Vec<ChatConversationMessage>, ServeError> {
        messages
            .iter()
            .map(|message| {
                Ok(ChatConversationMessage {
                    role: message.role.clone(),
                    content: vec![ContentPart::Text(self.expand_parts(&message.content)?)],
                    name: None,
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                })
            })
            .collect()
    }

    fn expand_conversation_messages(
        &mut self,
        messages: &[ChatConversationMessage],
    ) -> Result<Vec<ChatConversationMessage>, ServeError> {
        messages
            .iter()
            .map(|message| {
                Ok(ChatConversationMessage {
                    role: message.role.clone(),
                    content: vec![ContentPart::Text(self.expand_parts(&message.content)?)],
                    name: message.name.clone(),
                    tool_call_id: message.tool_call_id.clone(),
                    tool_calls: message.tool_calls.clone(),
                })
            })
            .collect()
    }

    fn expand_parts(&mut self, parts: &[ContentPart]) -> Result<String, ServeError> {
        let mut text = String::new();
        for part in parts {
            match part {
                ContentPart::Text(segment) => {
                    self.validate_text(segment)?;
                    text.push_str(segment);
                }
                ContentPart::Image(input) => {
                    self.expand_image(&mut text, input, ImageDetail::Auto)?;
                }
                ContentPart::ImageWithDetail { input, detail } => {
                    self.expand_image(&mut text, input, *detail)?;
                }
                ContentPart::Audio { input, .. } => {
                    self.expand_audio(&mut text, self.process_audio(input)?)?;
                }
                ContentPart::Video { frames, audio } => {
                    for (index, frame) in frames.iter().enumerate() {
                        self.reserve_video_frames(1)?;
                        if index > 0 {
                            text.push(' ');
                        }
                        self.expand_video_image(&mut text, frame.timestamp, &frame.image)?;
                    }
                    if let Some(audio) = audio {
                        if !frames.is_empty() {
                            text.push(' ');
                        }
                        self.expand_audio(&mut text, self.process_audio(audio)?)?;
                    }
                }
                ContentPart::VideoContainer(input) => {
                    let limits = self.limits.clone();
                    let max_video_frames = limits.max_video_frames - self.video_frames;
                    let has_audio =
                        decode_h264_mp4(input, &limits, max_video_frames, |timestamp, image| {
                            self.reserve_video_frames(1)?;
                            self.expand_video_rgb(&mut text, timestamp, image)
                        })?;
                    if has_audio {
                        let values =
                            process_audio_bytes(&input.bytes, self.processor.profile, self.limits)?
                                .ok_or_else(|| {
                                    ServeError::InvalidRequest(
                                        "MP4 declares AAC audio but contains no decodable samples"
                                            .into(),
                                    )
                                })?;
                        self.expand_audio(&mut text, self.audio_media(values))?;
                    }
                }
            }
        }
        Ok(text)
    }

    fn reserve_video_frames(&mut self, count: usize) -> Result<(), ServeError> {
        let total = self
            .video_frames
            .checked_add(count)
            .ok_or_else(|| ServeError::InvalidRequest("video frame count overflow".into()))?;
        if total > self.limits.max_video_frames {
            return Err(ServeError::InvalidRequest(format!(
                "video frame count exceeds configured limit {}",
                self.limits.max_video_frames
            )));
        }
        self.video_frames = total;
        Ok(())
    }

    fn expand_image(
        &mut self,
        text: &mut String,
        input: &MediaInput,
        detail: ImageDetail,
    ) -> Result<(), ServeError> {
        const LOW_DETAIL_SOFT_TOKEN_LIMIT: usize = 70;

        let profile_limit = self.processor.profile.image_tokens;
        let detail_limit = match detail {
            ImageDetail::Low => profile_limit.min(LOW_DETAIL_SOFT_TOKEN_LIMIT),
            ImageDetail::Auto | ImageDetail::High => profile_limit,
        };
        let media = process_image(
            input,
            self.processor.profile,
            self.max_media_feature_rows().min(detail_limit),
            self.limits.max_media_pixels,
            None,
        )?;
        let marker = self.marker(
            Modality::Image,
            media,
            &self.processor.tokens.boi,
            self.token_ids.boi,
            &self.processor.tokens.image,
            self.token_ids.image,
            &self.processor.tokens.eoi,
            self.token_ids.eoi,
        )?;
        text.push_str(&marker);
        Ok(())
    }

    fn validate_text(&self, text: &str) -> Result<(), ServeError> {
        if text.contains('\u{e000}') || text.contains('\u{e001}') {
            return Err(ServeError::InvalidRequest(
                "text contains a reserved media placeholder marker".into(),
            ));
        }
        if self
            .processor
            .tokens
            .all()
            .into_iter()
            .any(|token| text.contains(token))
        {
            return Err(ServeError::InvalidRequest(
                "text contains a reserved Gemma4 media token".into(),
            ));
        }
        Ok(())
    }

    fn process_audio(&self, input: &MediaInput) -> Result<ProcessedMedia, ServeError> {
        let values = process_audio(input, self.processor.profile, self.limits)?;
        Ok(self.audio_media(values))
    }

    fn audio_media(&self, values: Vec<f32>) -> ProcessedMedia {
        let frame = self.processor.profile.audio_samples_per_token;
        ProcessedMedia::Audio {
            shape: [values.len() / frame, frame],
            values,
        }
    }

    fn expand_audio(&mut self, text: &mut String, media: ProcessedMedia) -> Result<(), ServeError> {
        let marker = self.marker(
            Modality::Audio,
            media,
            &self.processor.tokens.boa,
            self.token_ids.boa,
            &self.processor.tokens.audio,
            self.token_ids.audio,
            &self.processor.tokens.eoa,
            self.token_ids.eoa,
        )?;
        text.push_str(&marker);
        Ok(())
    }

    fn expand_video_image(
        &mut self,
        text: &mut String,
        timestamp: Duration,
        input: &MediaInput,
    ) -> Result<(), ServeError> {
        let media = process_image(
            input,
            self.processor.profile,
            self.max_media_feature_rows()
                .min(self.processor.profile.video_tokens),
            self.limits.max_media_pixels,
            Some(timestamp),
        )?;
        self.append_video_media(text, timestamp, media)
    }

    fn expand_video_rgb(
        &mut self,
        text: &mut String,
        timestamp: Duration,
        image: image::RgbImage,
    ) -> Result<(), ServeError> {
        let media = process_image_rgb(
            image,
            self.processor.profile,
            self.max_media_feature_rows()
                .min(self.processor.profile.video_tokens),
            self.limits.max_media_pixels,
            Some(timestamp),
        )?;
        self.append_video_media(text, timestamp, media)
    }

    fn append_video_media(
        &mut self,
        text: &mut String,
        timestamp: Duration,
        media: ProcessedMedia,
    ) -> Result<(), ServeError> {
        let marker = self.marker(
            Modality::Video,
            media,
            &self.processor.tokens.boi,
            self.token_ids.boi,
            &self.processor.tokens.video,
            self.token_ids.video,
            &self.processor.tokens.eoi,
            self.token_ids.eoi,
        )?;
        text.push_str(&format_gemma4_timestamp(timestamp));
        text.push(' ');
        text.push_str(&marker);
        Ok(())
    }

    fn max_media_feature_rows(&self) -> usize {
        self.step_row_budget - 2
    }

    #[allow(clippy::too_many_arguments)]
    fn marker(
        &mut self,
        modality: Modality,
        media: ProcessedMedia,
        opening: &str,
        opening_token_id: u32,
        feature: &str,
        feature_token_id: u32,
        closing: &str,
        closing_token_id: u32,
    ) -> Result<String, ServeError> {
        let expected_rows = processed_media_rows(&media);
        if expected_rows == 0 {
            return Err(ServeError::InvalidRequest(
                "media processor returned zero feature rows".into(),
            ));
        }
        if expected_rows > self.max_media_feature_rows() {
            return Err(ServeError::InvalidRequest(format!(
                "Gemma4 {modality:?} media needs {} feature rows plus two marker rows, exceeding decoder step budget {}",
                expected_rows, self.step_row_budget
            )));
        }
        let index = self.markers.len();
        let sentinel = format!("\u{e000}furiosa-opt-media-{index}\u{e001}");
        let mut replacement =
            String::with_capacity(opening.len() + feature.len() * expected_rows + closing.len());
        replacement.push_str(opening);
        for _ in 0..expected_rows {
            replacement.push_str(feature);
        }
        replacement.push_str(closing);
        self.markers.push(PendingMediaMarker {
            sentinel: sentinel.clone(),
            replacement,
            modality,
            opening_token_id,
            feature_token_id,
            closing_token_id,
            expected_rows,
            media,
        });
        Ok(sentinel)
    }

    fn materialize(
        self,
        rendered: String,
    ) -> Result<(String, Vec<PendingMediaMarker>), ServeError> {
        if self
            .processor
            .tokens
            .all()
            .into_iter()
            .any(|token| rendered.contains(token))
        {
            return Err(ServeError::InvalidRequest(
                "rendered prompt contains a reserved Gemma4 media token".into(),
            ));
        }
        let rendered = materialize_markers(
            rendered,
            self.markers
                .iter()
                .map(|marker| (marker.sentinel.as_str(), marker.replacement.as_str())),
        )?;
        Ok((rendered, self.markers))
    }
}

fn materialize_markers<'a>(
    mut rendered: String,
    markers: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Result<String, ServeError> {
    let mut cursor = 0;
    for (sentinel, replacement) in markers {
        if rendered.matches(sentinel).count() != 1 {
            return Err(ServeError::InvalidRequest(
                "chat template duplicated or changed a media placeholder".into(),
            ));
        }
        let Some(relative) = rendered[cursor..].find(sentinel) else {
            return Err(ServeError::InvalidRequest(
                "chat template changed or reordered a media placeholder".into(),
            ));
        };
        let start = cursor + relative;
        let end = start + sentinel.len();
        rendered.replace_range(start..end, replacement);
        cursor = start + replacement.len();
    }
    Ok(rendered)
}

fn prompt_has_media(prompt: &Prompt) -> bool {
    let has_media = |parts: &[ContentPart]| {
        parts
            .iter()
            .any(|part| !matches!(part, ContentPart::Text(_)))
    };
    match prompt {
        Prompt::Text(_) | Prompt::TokenIds(_) => false,
        Prompt::Media(parts) => has_media(parts),
        Prompt::Chat(messages) => messages.iter().any(|message| has_media(&message.content)),
        Prompt::ChatWithTools { messages, .. } => {
            messages.iter().any(|message| has_media(&message.content))
        }
    }
}

fn processed_media_rows(media: &ProcessedMedia) -> usize {
    match media {
        ProcessedMedia::Image { shape, .. } | ProcessedMedia::Audio { shape, .. } => shape[0],
    }
}

fn format_gemma4_timestamp(timestamp: Duration) -> String {
    let seconds = timestamp.as_secs();
    format!("{:02}:{:02}", seconds / 60, seconds % 60)
}

fn align_media_markers(
    token_ids: &[u32],
    markers: Vec<PendingMediaMarker>,
) -> Result<Vec<PreparedMediaSegment>, ServeError> {
    let mut cursor = 0usize;
    let mut output = Vec::with_capacity(markers.len());
    for marker in markers {
        let opening = token_ids[cursor..]
            .iter()
            .position(|&token| token == marker.opening_token_id)
            .map(|relative| cursor + relative)
            .ok_or_else(|| {
                ServeError::InvalidRequest("tokenizer omitted a Gemma4 media start marker".into())
            })?;
        let feature_start = opening + 1;
        let feature_end = feature_start
            .checked_add(marker.expected_rows)
            .ok_or_else(|| ServeError::InvalidRequest("media span overflows".into()))?;
        let closing = *token_ids.get(feature_end).ok_or_else(|| {
            ServeError::InvalidRequest("tokenizer truncated a Gemma4 media span".into())
        })?;
        if closing != marker.closing_token_id
            || token_ids[feature_start..feature_end]
                .iter()
                .any(|&token| token != marker.feature_token_id)
        {
            return Err(ServeError::InvalidRequest(format!(
                "Gemma4 {:?} marker has feature-token geometry different from {} processed rows",
                marker.modality, marker.expected_rows
            )));
        }
        output.push(PreparedMediaSegment {
            modality: marker.modality,
            atomic_token_span: opening
                ..feature_end
                    .checked_add(1)
                    .ok_or_else(|| ServeError::InvalidRequest("media span overflows".into()))?,
            feature_token_span: feature_start..feature_end,
            media: marker.media,
        });
        cursor = feature_end + 1;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn materializes_media_markers_once_in_order() {
        let rendered = materialize_markers(
            "user: <first> then <second>".into(),
            [("<first>", "[image]"), ("<second>", "[audio]")],
        )
        .unwrap();

        assert_eq!(rendered, "user: [image] then [audio]");
    }

    #[test]
    fn rejects_duplicated_media_markers() {
        let error = materialize_markers(
            "user: <first> and again <first>".into(),
            [("<first>", "[image]")],
        )
        .unwrap_err();

        assert!(matches!(error, ServeError::InvalidRequest(_)));
    }

    #[test]
    fn rejects_reordered_media_markers() {
        let error = materialize_markers(
            "user: <second> then <first>".into(),
            [("<first>", "[image]"), ("<second>", "[audio]")],
        )
        .unwrap_err();

        assert!(matches!(error, ServeError::InvalidRequest(_)));
    }
}
