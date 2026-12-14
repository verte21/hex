pub(crate) mod app_model_switching;
pub(crate) mod artifacts;
pub(crate) mod auto_languages;
pub(crate) mod background_priority;
#[cfg(target_os = "macos")]
pub(crate) mod benchmark;
pub(crate) mod cjk_spacing;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub(crate) mod cpu_floor;
pub(crate) mod custom_models;
pub(crate) mod definitions;
pub(crate) mod engine;
pub(crate) mod file_transcript;
pub(crate) mod found_models;
pub(crate) mod gguf_header;
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
pub(crate) mod gguf_session;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) mod gpu_health;
pub(crate) mod hf_endpoint;
pub(crate) mod keyboard_model_switching;
pub(crate) mod languages;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) mod local_transcriber;
pub(crate) mod model_benchmarks;
pub(crate) mod model_details;
pub(crate) mod models;
pub(crate) mod other_model;
pub(crate) mod pause_segmenter;
pub(crate) mod pieces;
#[cfg(any(target_os = "macos", target_os = "windows", test))]
pub(crate) mod preparation;
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
pub(crate) mod prompt_echo;
pub(crate) mod readiness;
pub(crate) mod service;
pub(crate) mod speech_detector;
pub(crate) mod stream;
pub(crate) mod stream_tuning;
pub(crate) mod subtitle_credits;
pub(crate) mod transcript;

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
use color_eyre::eyre::Result;
use serde::{Deserialize, Serialize};

#[cfg(target_os = "macos")]
use crate::apple_speech::AppleSpeech;
#[cfg(target_os = "macos")]
use crate::parakeet::Parakeet;
use crate::transcription::models::TranscriptionModelId;
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
use crate::transcription::models::TranscriptionSelection;
#[cfg(target_os = "macos")]
use crate::transcription::models::{ModelRuntime, validate};
pub use crate::transcription::transcript::Heard;
#[cfg(target_os = "macos")]
pub use crate::transcription::transcript::{Transcript, TranscriptSegment};

/// Silence after a Unified English clip (400 ms at 16 kHz), so the model
/// has the context to emit the final word and its closing punctuation
/// (issue 657: sentences lost their full stop or question mark).
pub(crate) const UNIFIED_ENGLISH_TRAILING_SILENCE_SAMPLES: usize = 6_400;

/// Where a loaded speech model runs, for `hex status` and Settings.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct SpeechBackend {
    /// The backend that runs it: `cpu`, `vulkan`, `cuda`, `rocm`, `metal`, or
    /// another backend's name.
    pub kind: String,
    /// The device as the backend describes it: "AMD Radeon RX 9060 XT" on a
    /// GPU, or ggml's CPU description (usually the processor name) on the CPU.
    #[serde(default)]
    pub device: String,
    /// This launch runs on the CPU because the GPU crashed twice starting
    /// (Windows' `gpu-start.pending`, #662).
    #[serde(default)]
    pub crash_fallback: bool,
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
pub(crate) trait WarmableModel: Sized {
    fn matches_selection(&self, selection: &TranscriptionSelection) -> bool;
    fn try_switch_language_in_place(&mut self, selection: &TranscriptionSelection) -> Result<bool>;
    fn prewarm(&mut self) -> Result<()>;
    fn occupies_gpu(&self) -> bool {
        false
    }
    fn exhausted_gpu_memory(&self) -> bool {
        false
    }
    fn load_selection(selection: &TranscriptionSelection) -> Result<Self>;
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
pub(crate) fn activate_in_place<M: WarmableModel>(
    active: &mut M,
    spare: &mut Option<Box<M>>,
    selection: &TranscriptionSelection,
) -> Result<()> {
    activate_in_place_with(active, spare, selection, M::load_selection)
}

#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
fn activate_in_place_with<M: WarmableModel>(
    active: &mut M,
    spare: &mut Option<Box<M>>,
    selection: &TranscriptionSelection,
    mut load: impl FnMut(&TranscriptionSelection) -> Result<M>,
) -> Result<()> {
    if active.matches_selection(selection) {
        return Ok(());
    }
    if active.try_switch_language_in_place(selection)? {
        tracing::info!(
            model = selection.model.as_str(),
            language = %selection.language,
            "switched transcription language in place"
        );
        return Ok(());
    }
    let spare_matches = match spare.as_deref_mut() {
        Some(spare_model) if spare_model.matches_selection(selection) => true,
        Some(spare_model) => spare_model.try_switch_language_in_place(selection)?,
        None => false,
    };
    if spare_matches {
        if let Some(spare_model) = spare.as_deref_mut() {
            std::mem::swap(active, spare_model);
        }
        active.prewarm()?;
        tracing::info!(
            model = selection.model.as_str(),
            language = %selection.language,
            "switched to warm spare transcription model"
        );
        return Ok(());
    }
    *spare = None;
    let active_occupied_gpu = active.occupies_gpu();
    let candidate = load(selection)?;
    if active_occupied_gpu && candidate.exhausted_gpu_memory() {
        *active = candidate;
        if let Ok(reloaded_on_gpu) = load(selection) {
            *active = reloaded_on_gpu;
        }
        return Ok(());
    }
    let previous = std::mem::replace(active, candidate);
    *spare = Some(Box::new(previous));
    Ok(())
}

#[cfg(target_os = "macos")]
pub enum Transcriber {
    Gguf(Box<Parakeet>),
    AppleSpeech(AppleSpeech),
}

#[cfg(target_os = "macos")]
#[derive(Default)]
pub struct WarmTranscriber {
    active: Option<Transcriber>,
    spare: Option<Box<Transcriber>>,
}

#[cfg(target_os = "macos")]
impl Transcriber {
    pub fn load() -> Result<Self> {
        let (_, selection) = crate::app_settings::transcription_selection();
        Self::load_selection(&selection)
    }

    pub fn load_selection(selection: &TranscriptionSelection) -> Result<Self> {
        match validate(selection)?.runtime {
            ModelRuntime::Gguf(_) => Parakeet::load_selection(selection)
                .map(Box::new)
                .map(Self::Gguf),
            ModelRuntime::AppleSpeech => AppleSpeech::load(selection).map(Self::AppleSpeech),
        }
    }

    pub fn matches_selection(&self, selection: &TranscriptionSelection) -> bool {
        match self {
            Self::Gguf(model) => model.matches_selection(selection),
            Self::AppleSpeech(model) => model.matches_selection(selection),
        }
    }

    /// Brings an idle GGUF model's weights back before audio arrives (see
    /// [`Parakeet::prewarm`]). Apple Speech has no weights of Hex's to warm.
    pub fn prewarm(&mut self) -> Result<()> {
        match self {
            Self::Gguf(model) => model.prewarm(),
            Self::AppleSpeech(_) => Ok(()),
        }
    }

    /// Transcribe normalized 16 kHz audio. Backend padding is applied once here,
    /// before GGUF chunking or any hex retranscription.
    pub fn transcribe(&mut self, samples: Vec<f32>) -> Result<String> {
        self.transcribe_with_language(samples)
            .map(|heard| heard.text)
    }

    /// [`Self::transcribe`] with the language the model reported hearing;
    /// Apple Speech reports none.
    pub fn transcribe_with_language(&mut self, mut samples: Vec<f32>) -> Result<Heard> {
        match self {
            Self::Gguf(model) => {
                pad_gguf_samples(&mut samples, model.model_id());
                model.transcribe_with_language(&samples)
            }
            Self::AppleSpeech(model) => model.transcribe(&samples).map(|result| result.text.into()),
        }
    }

    /// Transcribe one normalized segment with the same input preparation as
    /// plain dictation. The caller retains ownership of segment offsets.
    pub fn transcribe_segments(&mut self, mut samples: Vec<f32>) -> Result<Transcript> {
        match self {
            Self::Gguf(model) => {
                pad_gguf_samples(&mut samples, model.model_id());
                model.transcribe_segments(&samples)
            }
            Self::AppleSpeech(model) => model.transcribe(&samples),
        }
    }

    /// [`Self::transcribe_segments`] in `language` for this run only. Apple
    /// Speech keeps the locale it was loaded with.
    pub fn transcribe_segments_in(
        &mut self,
        mut samples: Vec<f32>,
        language: &str,
    ) -> Result<Transcript> {
        match self {
            Self::Gguf(model) => {
                pad_gguf_samples(&mut samples, model.model_id());
                model.transcribe_segments_in(&samples, language)
            }
            Self::AppleSpeech(model) => model.transcribe(&samples),
        }
    }

    /// A complete clip with its native timings, padded exactly as
    /// [`Self::transcribe`] pads it so the text matches an untimed request.
    pub fn transcribe_timed(&mut self, mut samples: Vec<f32>) -> Result<Transcript> {
        match self {
            Self::Gguf(model) => {
                pad_gguf_samples(&mut samples, model.model_id());
                model.transcribe_timed(&samples)
            }
            // Apple Speech segments the whole clip itself.
            Self::AppleSpeech(model) => model.transcribe(&samples),
        }
    }

    /// The finest native timings this backend gives: Apple Speech segments,
    /// and a GGUF model what its metadata advertises.
    pub fn timestamps(&self) -> crate::transcription::transcript::TimestampLevel {
        match self {
            Self::Gguf(model) => model.timestamps(),
            Self::AppleSpeech(_) => crate::transcription::transcript::TimestampLevel::Segment,
        }
    }
}

#[cfg(target_os = "macos")]
impl WarmableModel for Transcriber {
    fn matches_selection(&self, selection: &TranscriptionSelection) -> bool {
        Self::matches_selection(self, selection)
    }

    fn try_switch_language_in_place(&mut self, selection: &TranscriptionSelection) -> Result<bool> {
        match self {
            Self::Gguf(model) if model.matches_model(selection.model) => {
                model.set_language(selection)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn prewarm(&mut self) -> Result<()> {
        Self::prewarm(self)
    }

    fn load_selection(selection: &TranscriptionSelection) -> Result<Self> {
        Self::load_selection(selection)
    }
}

/// Pads a GGUF clip as dictation prepares it on every OS: the backend's
/// minimum duration, then the model's trailing silence. Applied after any
/// pause cut, so a trailing pause cannot trim that silence.
pub(crate) fn pad_gguf_samples(samples: &mut Vec<f32>, model: Option<TranscriptionModelId>) {
    crate::dictation::pad_for_parakeet(samples);
    samples.resize(samples.len() + trailing_silence_samples(model), 0.0);
}

/// Silence a clip of `model` gets after its audio, whole clip or stream.
pub(crate) fn trailing_silence_samples(model: Option<TranscriptionModelId>) -> usize {
    if model == Some(TranscriptionModelId::ParakeetUnifiedEnglish) {
        UNIFIED_ENGLISH_TRAILING_SILENCE_SAMPLES
    } else {
        0
    }
}

/// Whether a live stream of `model` must end its text with closing sentence
/// punctuation before it is trusted: Unified English's chunked decode drops
/// the mark its whole-clip run keeps (issue 1933).
pub(crate) fn requires_closing_mark(model: Option<TranscriptionModelId>) -> bool {
    model == Some(TranscriptionModelId::ParakeetUnifiedEnglish)
}

#[cfg(target_os = "macos")]
impl WarmTranscriber {
    /// A warm transcriber already serving `model`, for opt-in harnesses.
    #[cfg(test)]
    pub(crate) fn serving(model: Transcriber) -> Self {
        Self {
            active: Some(model),
            spare: None,
        }
    }

    pub fn load() -> Result<Self> {
        Ok(Self {
            active: Some(Transcriber::load()?),
            spare: None,
        })
    }

    pub(crate) fn model_id(&self) -> Option<TranscriptionModelId> {
        match &self.active {
            Some(Transcriber::Gguf(model)) => model.model_id(),
            Some(Transcriber::AppleSpeech(_)) => Some(TranscriptionModelId::AppleSpeech),
            None => None,
        }
    }

    /// The selection of the warm model when it is a GGUF model.
    pub(crate) fn gguf_selection(&self) -> Option<&TranscriptionSelection> {
        match &self.active {
            Some(Transcriber::Gguf(model)) => model.selection(),
            _ => None,
        }
    }

    /// Silence a live stream of the warm model hears before it finalizes,
    /// the same trailing silence its whole-clip runs get.
    pub(crate) fn stream_trailing_silence(&self) -> usize {
        match &self.active {
            Some(Transcriber::Gguf(model)) => trailing_silence_samples(model.model_id()),
            _ => 0,
        }
    }

    /// Whether a live stream of the warm model must end its text with closing
    /// sentence punctuation before it is trusted, as Unified English's does
    /// (issue 1933).
    pub(crate) fn stream_requires_closing_mark(&self) -> bool {
        match &self.active {
            Some(Transcriber::Gguf(model)) => requires_closing_mark(model.model_id()),
            _ => false,
        }
    }

    /// Whether the warm model streams with Parakeet's buffered chunk menus,
    /// whose first-word timestamp lags its audio.
    pub(crate) fn streams_buffered_parakeet(&mut self) -> bool {
        match &mut self.active {
            Some(Transcriber::Gguf(model)) => model.streams_buffered_parakeet(),
            _ => false,
        }
    }

    /// Stream options of the warm model, when it can stream on its device.
    pub(crate) fn stream_options(&self) -> Option<&transcribe_cpp::StreamOptions> {
        match &self.active {
            Some(Transcriber::Gguf(model)) => model.stream_options(),
            _ => None,
        }
    }

    /// Whether the warm model's family can stream on some device.
    pub(crate) fn supports_streaming(&self) -> bool {
        match &self.active {
            Some(Transcriber::Gguf(model)) => model.supports_streaming(),
            _ => false,
        }
    }

    /// Re-probes the live stream when Labs › Faster live text or an env
    /// override changed, so the next capture streams with it.
    pub(crate) fn refresh_stream(&mut self) {
        if let Some(Transcriber::Gguf(model)) = &mut self.active {
            model.refresh_stream();
        }
    }

    pub(crate) fn with_stream<R>(
        &mut self,
        stream_options: &transcribe_cpp::StreamOptions,
        cancel: &transcribe_cpp::CancelToken,
        drive: impl FnOnce(&mut transcribe_cpp::Stream<'_>) -> R,
    ) -> transcribe_cpp::Result<R> {
        match &mut self.active {
            Some(Transcriber::Gguf(model)) => model.with_stream(stream_options, cancel, drive),
            _ => Err(transcribe_cpp::Error::NotImplemented(
                "the active transcriber cannot stream".into(),
            )),
        }
    }

    /// Brings the loaded model's weights back before a dictation's audio
    /// arrives (see [`Transcriber::prewarm`]); nothing loaded, nothing to warm.
    pub(crate) fn prewarm(&mut self) -> Result<()> {
        self.active.as_mut().map_or(Ok(()), Transcriber::prewarm)
    }

    /// The loaded model, without switching or loading one.
    pub(crate) fn active(&mut self) -> Option<&mut Transcriber> {
        self.active.as_mut()
    }

    pub fn activate(&mut self, selection: &TranscriptionSelection) -> Result<&mut Transcriber> {
        match &mut self.active {
            Some(active) => activate_in_place(active, &mut self.spare, selection)?,
            None => self.active = Some(Transcriber::load_selection(selection)?),
        }
        Ok(self
            .active
            .as_mut()
            .expect("activated transcriber must be available"))
    }
}

#[cfg(all(
    test,
    any(target_os = "macos", target_os = "linux", target_os = "windows")
))]
mod warm_pair_tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use color_eyre::eyre::{Result, eyre};

    use super::{WarmableModel, activate_in_place_with};
    use crate::transcription::models::{TranscriptionModelId, TranscriptionSelection};

    struct FakeModel {
        selection: TranscriptionSelection,
        supports_in_place_language_switch: bool,
        on_gpu: bool,
        gpu_full: bool,
        prewarm_count: usize,
        alive_counter: Rc<Cell<usize>>,
    }

    impl FakeModel {
        fn new(
            selection: TranscriptionSelection,
            supports_in_place_language_switch: bool,
            on_gpu: bool,
            gpu_full: bool,
            alive_counter: Rc<Cell<usize>>,
        ) -> Self {
            alive_counter.set(alive_counter.get() + 1);
            Self {
                selection,
                supports_in_place_language_switch,
                on_gpu,
                gpu_full,
                prewarm_count: 0,
                alive_counter,
            }
        }
    }

    impl Drop for FakeModel {
        fn drop(&mut self) {
            self.alive_counter.set(self.alive_counter.get() - 1);
        }
    }

    impl WarmableModel for FakeModel {
        fn matches_selection(&self, selection: &TranscriptionSelection) -> bool {
            &self.selection == selection
        }

        fn try_switch_language_in_place(
            &mut self,
            selection: &TranscriptionSelection,
        ) -> Result<bool> {
            if !self.supports_in_place_language_switch || self.selection.model != selection.model {
                return Ok(false);
            }
            self.selection = selection.clone();
            Ok(true)
        }

        fn prewarm(&mut self) -> Result<()> {
            self.prewarm_count += 1;
            Ok(())
        }

        fn occupies_gpu(&self) -> bool {
            self.on_gpu
        }

        fn exhausted_gpu_memory(&self) -> bool {
            self.gpu_full
        }

        fn load_selection(_selection: &TranscriptionSelection) -> Result<Self> {
            Err(eyre!("test models use explicit loader closures"))
        }
    }

    fn selection(model: TranscriptionModelId, language: &str) -> TranscriptionSelection {
        TranscriptionSelection {
            model,
            language: language.into(),
        }
    }

    #[test]
    fn switches_language_in_place_without_loading_or_allocating_spare() {
        let alive = Rc::new(Cell::new(0));
        let mut active = FakeModel::new(
            selection(TranscriptionModelId::WhisperLargeV3Turbo, "en"),
            true,
            true,
            false,
            alive.clone(),
        );
        let mut spare = None;

        activate_in_place_with(
            &mut active,
            &mut spare,
            &selection(TranscriptionModelId::WhisperLargeV3Turbo, "pl"),
            |_| panic!("same GGUF model must switch language in place"),
        )
        .unwrap();

        assert_eq!(active.selection.language, "pl");
        assert!(spare.is_none());
        assert_eq!(alive.get(), 1);
    }

    #[test]
    fn swaps_between_active_and_warm_spare_and_prewarms_restored_model() {
        let alive = Rc::new(Cell::new(0));
        let english = selection(TranscriptionModelId::ParakeetUnifiedEnglish, "en");
        let polish = selection(TranscriptionModelId::WhisperLargeV3Turbo, "pl");
        let spanish = selection(TranscriptionModelId::WhisperLargeV3Turbo, "es");
        let mut active = FakeModel::new(english.clone(), true, true, false, alive.clone());
        let mut spare = None;
        let mut loads = 0;

        activate_in_place_with(&mut active, &mut spare, &polish, |requested| {
            loads += 1;
            Ok(FakeModel::new(
                requested.clone(),
                true,
                true,
                false,
                alive.clone(),
            ))
        })
        .unwrap();
        assert_eq!(loads, 1);
        assert_eq!(active.selection, polish);
        assert_eq!(spare.as_ref().unwrap().selection, english);
        assert_eq!(alive.get(), 2);

        activate_in_place_with(&mut active, &mut spare, &english, |_| {
            panic!("warm spare must swap without reloading")
        })
        .unwrap();
        assert_eq!(active.selection, english);
        assert_eq!(active.prewarm_count, 1);
        assert_eq!(spare.as_ref().unwrap().selection, polish);

        activate_in_place_with(&mut active, &mut spare, &spanish, |_| {
            panic!("warm spare with matching model must update language in place")
        })
        .unwrap();
        assert_eq!(active.selection, spanish);
        assert_eq!(active.prewarm_count, 1);
        assert_eq!(spare.as_ref().unwrap().selection, english);
    }

    #[test]
    fn evicts_old_spare_before_loading_third_model_to_cap_peak_at_two_models() {
        let alive = Rc::new(Cell::new(0));
        let peak_alive = Rc::new(Cell::new(0));
        let first = selection(TranscriptionModelId::ParakeetUnifiedEnglish, "en");
        let second = selection(TranscriptionModelId::ParakeetV3, "pl");
        let third = selection(TranscriptionModelId::WhisperLargeV3Turbo, "de");

        let mut active = FakeModel::new(first, true, true, false, alive.clone());
        let mut spare = Some(Box::new(FakeModel::new(
            second.clone(),
            true,
            true,
            false,
            alive.clone(),
        )));
        assert_eq!(alive.get(), 2);

        activate_in_place_with(&mut active, &mut spare, &third, |requested| {
            let model = FakeModel::new(requested.clone(), true, true, false, alive.clone());
            peak_alive.set(peak_alive.get().max(alive.get()));
            Ok(model)
        })
        .unwrap();

        assert_eq!(peak_alive.get(), 2);
        assert_eq!(alive.get(), 2);
        assert_eq!(active.selection, third);
        assert_eq!(
            spare.as_ref().unwrap().selection.model,
            TranscriptionModelId::ParakeetUnifiedEnglish
        );
    }

    #[test]
    fn frees_occupied_gpu_and_reloads_single_model_when_gpu_memory_is_exhausted() {
        let alive = Rc::new(Cell::new(0));
        let gpu_models = Rc::new(Cell::new(0));
        let first = selection(TranscriptionModelId::ParakeetUnifiedEnglish, "en");
        let second = selection(TranscriptionModelId::ParakeetV3, "pl");

        let mut active = FakeModel::new(first, true, true, false, alive.clone());
        gpu_models.set(1);
        let mut spare = None;
        let mut attempts = 0;

        activate_in_place_with(&mut active, &mut spare, &second, |requested| {
            attempts += 1;
            if attempts == 1 {
                Ok(FakeModel::new(
                    requested.clone(),
                    true,
                    false,
                    true,
                    alive.clone(),
                ))
            } else {
                assert_eq!(alive.get(), 1);
                Ok(FakeModel::new(
                    requested.clone(),
                    true,
                    true,
                    false,
                    alive.clone(),
                ))
            }
        })
        .unwrap();

        assert_eq!(attempts, 2);
        assert!(active.on_gpu);
        assert!(!active.gpu_full);
        assert!(spare.is_none());
        assert_eq!(alive.get(), 1);
    }

    #[test]
    fn preserves_active_model_when_loading_new_selection_fails() {
        let alive = Rc::new(Cell::new(0));
        let english = selection(TranscriptionModelId::ParakeetUnifiedEnglish, "en");
        let polish = selection(TranscriptionModelId::ParakeetV3, "pl");
        let mut active = FakeModel::new(english.clone(), true, true, false, alive.clone());
        let mut spare = None;

        let error = activate_in_place_with(&mut active, &mut spare, &polish, |_| {
            Err(eyre!("missing model"))
        })
        .unwrap_err();

        assert!(error.to_string().contains("missing model"));
        assert_eq!(active.selection, english);
        assert!(spare.is_none());
        assert_eq!(alive.get(), 1);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod apple_speech_tests {
    use super::Transcript;

    #[test]
    fn apple_bridge_transcript_uses_the_canonical_wire_shape() {
        let transcript: Transcript = serde_json::from_str(
            r#"{"text":"hello","segments":[{"startMs":10,"endMs":40,"text":"hello"}]}"#,
        )
        .unwrap();

        assert_eq!(transcript.text, "hello");
        assert_eq!(transcript.segments.len(), 1);
        assert_eq!(transcript.segments[0].start_ms, 10);
        assert_eq!(transcript.segments[0].end_ms, 40);
    }
}

#[cfg(test)]
mod padding_tests {
    use super::{UNIFIED_ENGLISH_TRAILING_SILENCE_SAMPLES, pad_gguf_samples};
    use crate::transcription::models::TranscriptionModelId;

    #[test]
    fn unified_english_gets_trailing_silence_for_final_token_context() {
        let mut samples = vec![0.5; 32_000];

        pad_gguf_samples(
            &mut samples,
            Some(TranscriptionModelId::ParakeetUnifiedEnglish),
        );

        assert_eq!(
            samples.len(),
            32_000 + UNIFIED_ENGLISH_TRAILING_SILENCE_SAMPLES
        );
        assert!(samples[..32_000].iter().all(|sample| *sample == 0.5));
        assert!(samples[32_000..].iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn other_gguf_models_do_not_get_trailing_silence() {
        let mut samples = vec![0.5; 32_000];

        pad_gguf_samples(&mut samples, Some(TranscriptionModelId::ParakeetV2));

        assert_eq!(samples.len(), 32_000);
    }

    #[test]
    fn short_unified_input_is_minimum_padded_before_trailing_context() {
        let mut samples = vec![0.5; 1_600];
        pad_gguf_samples(
            &mut samples,
            Some(TranscriptionModelId::ParakeetUnifiedEnglish),
        );

        // The 400 ms context is additional to the 1.5 s minimum, not part of it.
        assert_eq!(
            samples.len(),
            24_000 + UNIFIED_ENGLISH_TRAILING_SILENCE_SAMPLES
        );
        assert!(samples[..1_600].iter().all(|sample| *sample == 0.5));
        assert!(samples[1_600..].iter().all(|sample| *sample == 0.0));
    }
}

#[cfg(test)]
mod closing_mark_tests {
    use super::requires_closing_mark;
    use crate::transcription::models::{CustomModelId, TranscriptionModelId};

    #[test]
    fn only_unified_english_streams_require_a_closing_mark() {
        assert!(requires_closing_mark(Some(
            TranscriptionModelId::ParakeetUnifiedEnglish
        )));
        assert!(!requires_closing_mark(None));
        assert!(!requires_closing_mark(Some(
            TranscriptionModelId::ParakeetV2
        )));
        assert!(!requires_closing_mark(Some(TranscriptionModelId::Custom(
            CustomModelId::parse("custom-0123456789abcdef").expect("16 hex digits")
        ))));
    }
}
