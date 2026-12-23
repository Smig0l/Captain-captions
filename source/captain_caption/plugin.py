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

from unmanic.libs.library import Library
from unmanic.libs.unplugins.settings import PluginSettings

from captain_caption.lib import media

logger = logging.getLogger("Unmanic.Plugin.captain_caption")

RESULT_FILE = "captain_caption.result.json"
SRT_FILE = "captain_caption.srt"
UNCHANGED = ("no_speech", "no_audio", "already_done", "srt_only", "srt")     # outcomes that leave the video as it is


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
        "output_dir":          "",
        "skip_english_subs":   False,
        "titles":              "",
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
        srt_option = {"label": "Also save an .en.srt file next to the video"}
        if self.get_setting("mode") == "srt":
            srt_option["display"] = "hidden"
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
                ("embed", "Do not burn: add as a subtitle track (no re-encoding)"),
                ("srt", "Do not burn: only save an .en.srt file, leave the video untouched"),
            ]),
            "caption_size":        _select("Text size", [
                ("small", "Small"), ("medium", "Medium"), ("large", "Large")], **burn_only),
            "quality":             _select("Video quality", [
                ("high", "High (visually lossless, larger files)"), ("balanced", "Balanced"),
                ("small", "Smaller files")], **burn_only),
            "preset":              _select("Encoding speed", [
                ("slow", "Slow (smaller files)"), ("medium", "Medium"), ("fast", "Fast"),
                ("veryfast", "Very fast (larger files)")], **burn_only),
            "save_srt":            srt_option,
            "output_dir":          {"label": "Output folder (empty = same folder as the source, replacing it)",
                                    "input_type": "browse_directory"},
            "skip_english_subs":   {"label": "Skip videos that already contain an English subtitle track"},
            "titles":              {"label": "Only process these titles, one per line, * and ? are wildcards, "
                                             "e.g. *matrix* or Breaking Bad/* (empty = all)",
                                    "input_type": "textarea"},
            "video_codecs":        {"label": "Only process these video codecs, e.g. h265 or h265,h264 (empty = all)"},
            "extensions":          {"label": "File extensions to process (comma separated)"},
            "model_dir":           {"label": "Folder for downloaded models (empty = Unmanic's config folder)",
                                    "input_type": "browse_directory"},
            "threads":             {"label": "CPU threads (0 = all available)"},
        }


def _history(settings):
    return media.History(settings.get_profile_directory())


def _known_status(settings, path):
    """How this file was finished earlier, or None if there is (still) something to do."""
    status = _history(settings).get(path)
    # An .srt made on request does not stand in the way of burning or embedding chosen later.
    return None if status == "srt" and settings.get_setting("mode") != "srt" else status


def _relative(library_id, path):
    """Path inside the library, or just the file name for a file from elsewhere."""
    relative = os.path.relpath(path, Library(library_id).get_path())
    return os.path.basename(path) if relative.startswith("..") else relative


def _title_wanted(settings, library_id, path):
    patterns = settings.get_setting("titles")
    return not patterns.strip() or media.title_allowed(_relative(library_id, path), patterns)


def _destination(settings, library_id, source):
    """Final path of the result. A separate output folder mirrors the library's subfolders."""
    folder = settings.get_setting("output_dir").strip()
    if not folder:
        return source
    return os.path.normpath(os.path.join(folder, _relative(library_id, source)))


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
    if not _title_wanted(settings, data.get("library_id"), path):
        return

    history = _history(settings)
    if _known_status(settings, path):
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
    status = _known_status(settings, original) if os.path.exists(original) else None
    if status:
        cache = os.path.dirname(os.path.abspath(data["file_out"]))
        os.makedirs(cache, exist_ok=True)
        with open(os.path.join(cache, RESULT_FILE), "w") as f:
            json.dump({"status": status if status in UNCHANGED else "already_done"}, f)
        return
    # The filters describe the source file, not what an earlier plugin in the flow made of it.
    if not _title_wanted(settings, data.get("library_id"), original) or not _wanted(
            settings, media.probe(original if os.path.exists(original) else source)):
        data["worker_log"].append("\nCaptain Caption: file does not match the configured filters, skipping\n")
        return

    destination = _destination(settings, data.get("library_id"), original)
    if (destination != original and settings.get_setting("mode") != "srt" and os.path.exists(destination)
            and not media.is_marked(media.probe(destination))):
        raise RuntimeError("'{}' already exists and was not made by this plugin".format(destination))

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
    """
    Send the result to the output folder if one is set. Leave the source untouched when nothing
    changed, instead of overwriting it with its own copy.
    """
    source = (data.get("source_data") or {}).get("abspath")
    result = _read_result(data.get("file_in"))
    if (result.get("status") in UNCHANGED
            and filecmp.cmp(source, data["file_in"], shallow=False)):
        data["run_default_file_copy"] = False
        data["remove_source_file"] = False
    elif result.get("status") in ("burned", "embedded"):
        settings = Settings(library_id=data.get("library_id"))
        destination = _destination(settings, data.get("library_id"), source)
        if destination != source:
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            data["copy_file"] = True
            data["file_out"] = destination
            data["run_default_file_copy"] = False
            data["remove_source_file"] = False


def _save_srt(cache_file, video):
    captions = os.path.join(os.path.dirname(cache_file), SRT_FILE)
    if not os.path.exists(captions):
        return
    base = os.path.splitext(video)[0]
    target = base + ".en.srt"
    if os.path.exists(target) and not filecmp.cmp(captions, target, shallow=False):
        target = base + ".ai.en.srt"      # never overwrite somebody's own subtitles
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(captions, target)
    logger.info("Saved captions to '%s'", target)


def on_postprocessor_task_results(data):
    """After the result is in place: save the SRT and remember the files."""
    if not data.get("task_processing_success") or not data.get("file_move_processes_success"):
        return
    cache_file = data.get("final_cache_path")
    result = _read_result(cache_file)
    if not result:
        return
    source = (data.get("source_data") or {}).get("abspath")
    videos = [p for p in data.get("destination_files") or [source] if p and os.path.exists(p)]
    settings = Settings(library_id=data.get("library_id"))
    history = _history(settings)
    # With an output folder the source stays, unmarked, in the library: remember it as well.
    for path in {*videos, *([source] if os.path.exists(source) else [])}:
        history.set(path, result["status"])
    _save_srt(cache_file, _destination(settings, data.get("library_id"), source))
