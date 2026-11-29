//! Labs › Second dictation shortcut in General: the key, and the optional
//! speech model and language it transcribes with.

use super::*;

pub(super) fn rows(ui: &Ui, p: Paint, layer: &mut Vec<El>) -> Vec<CardRow> {
    let mut rows = shortcut_rows(
        ui,
        p,
        "second-dictation-shortcut",
        &KEYBOARD,
        tr("Second dictation shortcut"),
        ShortcutTarget::SecondDictation,
        Some(tr("Dictates like the shortcut above")),
    );
    rows.push(model_row(ui, p, layer).into());
    rows
}

fn model_row(ui: &Ui, p: Paint, layer: &mut Vec<El>) -> El {
    super::super::speech_model::setting(
        ui,
        p,
        super::super::speech_model::SpeechRow {
            key: "second-dictation-transcription",
            model_key: "second-dictation-transcription-model",
            language_key: "second-dictation-transcription-language",
            title: tr("Second shortcut model"),
            description: Some(tr(
                "The model and language the second shortcut transcribes with",
            )),
            choice: ui.settings.second_dictation_transcription.clone(),
            empty_label: tr("Same as dictation"),
            model_menu: Menu::Pick("second-dictation-transcription-model"),
            language_menu: Menu::Pick("second-dictation-transcription-language"),
        },
        |model, fallback| model.language_for(fallback).to_owned(),
        |ui, choice| {
            ui.update(|settings| settings.second_dictation_transcription = choice);
        },
        layer,
    )
}
