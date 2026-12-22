#!/usr/bin/env python3
"""
Captain Caption - Unmanic plugin

scan -> skip finished files -> worker.py (extract audio, detect language, speech to English text,
burn or embed captions) -> Unmanic replaces the source -> remember the file.
"""
import filecmp
import json
import logging
import os
import shutil
import sys

from unmanic.libs.unplugins.settings import PluginSettings

from captain_caption.lib import media

logger = logging.getLogger("Unmanic.Plugin.captain_caption")

RESULT_FILE = "captain_caption.result.json"
SRT_FILE = "captain_caption.srt"
UNCHANGED = ("no_speech", "no_audio", "already_done", "srt_only")     # outcomes that leave the video as it is


def _select(label, options, **extra):
    return dict(label=label, input_type="select",
                select_options=[{"value": value, "label": text} for value, text in options], **extra)


class Settings(PluginSettings):
    settings = {
        "transcription_model": "parakeet",
        "translation_model":   "canary",
        "mode":                "burn",
        "caption_size":        "medium",
        "quality":             "high",
        "preset":              "medium",
        "save_srt":            False,
        "skip_english_subs":   False,
        "video_codecs":        "",
        "extensions":          "mkv,mp4,m4v,mov,webm,avi,wmv,flv,ts,m2ts,mpg,mpeg",
        "model_dir":           "",
        "threads":             "0",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.library_id:
            # Reading library settings before the global file exists makes Unmanic freeze the defaults
            # into a per-library file, and later changes to the global settings would be ignored.
            Settings().get_setting()
        burn_only = {"sub_setting": True}
        if self.get_setting("mode") != "burn":
            burn_only["display"] = "hidden"
        self.form_settings = {
            "transcription_model": _select("Model for English speech", [
                ("parakeet", "Parakeet TDT 0.6B v3 - fastest, most precise timing (recommended)"),
                ("whisper", "Whisper large-v3 - much slower"),
            ]),
            "translation_model":   _select("Model for translating other languages to English", [
                ("canary", "Canary 1B v2 for 24 European languages, Whisper large-v3 for the rest (recommended)"),
                ("whisper", "Whisper large-v3 for every language"),
            ]),
            "mode":                _select("Captions", [
                ("burn", "Burn into the picture (falls back to a subtitle track when impossible)"),
                ("embed", "Add as a subtitle track (no re-encoding)"),
            ]),
            "caption_size":        _select("Text size", [
                ("small", "Small"), ("medium", "Medium"), ("large", "Large")], **burn_only),
            "quality":             _select("Video quality", [
                ("high", "High (visually lossless, larger files)"), ("balanced", "Balanced"),
                ("small", "Smaller files")], **burn_only),
            "preset":              _select("Encoding speed", [
                ("slow", "Slow (smaller files)"), ("medium", "Medium"), ("fast", "Fast"),
                ("veryfast", "Very fast (larger files)")], **burn_only),
            "save_srt":            {"label": "Also save an .en.srt file next to the video"},
            "skip_english_subs":   {"label": "Skip videos that already contain an English subtitle track"},
            "video_codecs":        {"label": "Only process these video codecs, e.g. h265 or h265,h264 (empty = all)"},
            "extensions":          {"label": "File extensions to process (comma separated)"},
            "model_dir":           {"label": "Folder for downloaded models (empty = Unmanic's config folder)",
                                    "input_type": "browse_directory"},
            "threads":             {"label": "CPU threads (0 = all available)"},
        }


def _history(settings):
    return media.History(settings.get_profile_directory())


def _threads(value):
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _wanted(settings, info):
    """User filters. Not remembered in the history, so changing them takes effect on the next scan."""
    if not media.codec_allowed(info, settings.get_setting("video_codecs")):
        return False
    return not (settings.get_setting("skip_english_subs") and media.has_english_subtitles(info))


def _read_result(cache_file):
    """What worker.py reported for this task, or {}."""
    try:
        with open(os.path.join(os.path.dirname(cache_file), RESULT_FILE)) as f:
            return json.load(f)
    except (OSError, ValueError, TypeError):
        return {}


def on_library_management_file_test(data):
    """Queue videos that have audio and were not captioned before. Never vetoes other plugins."""
    path = data.get("path")
    settings = Settings(library_id=data.get("library_id"))
    allowed = {e.strip().lower().lstrip(".") for e in settings.get_setting("extensions").split(",") if e.strip()}
    if os.path.splitext(path)[1][1:].lower() not in allowed:
        return

    history = _history(settings)
    if history.get(path):
        return
    try:
        info = media.probe(path)
    except media.MediaError as e:
        logger.info("Skipping unreadable file '%s': %s", path, e)
        return
    if media.is_marked(info):
        history.set(path, "already_done")
        return
    if media.main_video(info)[1] is None or media.main_audio(info)[1] is None:
        history.set(path, "no_audio")
        return
    if not _wanted(settings, info):
        return
    data["add_file_to_pending_tasks"] = True


def on_worker_process(data):
    """Hand the file to worker.py. If it exits with an error the task fails and the source is kept."""
    settings = Settings(library_id=data.get("library_id"))
    source, original = data["file_in"], data.get("original_file_path") or data["file_in"]

    # Another plugin in the flow may have queued a file this one has already dealt with. Pass the
    # known status on, so the file is remembered again if that plugin changes it.
    status = _history(settings).get(original) if os.path.exists(original) else None
    if status:
        cache = os.path.dirname(os.path.abspath(data["file_out"]))
        os.makedirs(cache, exist_ok=True)
        with open(os.path.join(cache, RESULT_FILE), "w") as f:
            json.dump({"status": status if status in UNCHANGED else "already_done"}, f)
        return
    # The filters describe the source file, not what an earlier plugin in the flow made of it.
    if not _wanted(settings, media.probe(original if os.path.exists(original) else source)):
        data["worker_log"].append("\nCaptain Caption: file does not match the configured filters, skipping\n")
        return

    cache = os.path.dirname(os.path.abspath(data["file_out"]))
    profile = settings.get_profile_directory()
    job = {
        "file_in":     os.path.abspath(source),
        "file_out":    os.path.abspath(data["file_out"]),
        "result_file": os.path.join(cache, RESULT_FILE),
        "srt_file":    os.path.join(cache, SRT_FILE),
        "save_srt":    settings.get_setting("save_srt"),
        "model_dir":   settings.get_setting("model_dir").strip() or os.path.join(profile, "models"),
        "threads":     _threads(settings.get_setting("threads")),
    }
    for key in ("transcription_model", "translation_model", "mode", "caption_size", "quality", "preset"):
        job[key] = settings.get_setting(key)
    data["exec_command"] = [sys.executable, os.path.join(settings.get_plugin_directory(), "worker.py"), json.dumps(job)]


def on_postprocessor_file_movement(data):
    """Leave the source untouched when nothing changed, instead of overwriting it with its own copy."""
    source = (data.get("source_data") or {}).get("abspath")
    result = _read_result(data.get("file_in"))
    if (result.get("status") in UNCHANGED
            and filecmp.cmp(source, data["file_in"], shallow=False)):
        data["run_default_file_copy"] = False
        data["remove_source_file"] = False


def _save_srt(cache_file, video):
    captions = os.path.join(os.path.dirname(cache_file), SRT_FILE)
    if not os.path.exists(captions):
        return
    base = os.path.splitext(video)[0]
    target = base + ".en.srt"
    if os.path.exists(target):
        target = base + ".ai.en.srt"      # never overwrite somebody's own subtitles
    shutil.copyfile(captions, target)
    logger.info("Saved captions to '%s'", target)


def on_postprocessor_task_results(data):
    """After the source was replaced: save the SRT and remember the file."""
    if not data.get("task_processing_success") or not data.get("file_move_processes_success"):
        return
    cache_file = data.get("final_cache_path")
    result = _read_result(cache_file)
    if not result:
        return
    source = (data.get("source_data") or {}).get("abspath")
    videos = [p for p in data.get("destination_files") or [source] if p and os.path.exists(p)]
    history = _history(Settings(library_id=data.get("library_id")))
    for path in videos:
        history.set(path, result["status"])
    if videos:
        _save_srt(cache_file, videos[-1])
