#!/usr/bin/env python3
"""
Captions one video. Started by plugin.py as a separate process so the speech models never load
into Unmanic itself, their memory is returned when the job ends, and Unmanic can pause or stop it.

Usage: worker.py '<json job>'
"""
import fcntl
import json
import os
import shutil
import signal
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "site-packages"))
sys.path.insert(0, HERE)

from lib import captions, media  # noqa: E402

_last_percent = -1


def log(message):
    print(message, flush=True)


def progress(percent):
    """Unmanic reads a line holding only a number as the progress percentage."""
    global _last_percent
    percent = int(percent)
    if percent > _last_percent:
        _last_percent = percent
        print(percent, flush=True)


def finish(job, status, **extra):
    with open(job["result_file"], "w") as f:
        json.dump(dict(status=status, **extra), f)
    log("Result: {}".format(status))


def transcribe(job, info, work_dir):
    """Return (language, timed English words). The extracted audio is gone when this returns."""
    import numpy as np
    from lib import stt

    position, stream = media.main_audio(info)
    audio_file = os.path.join(work_dir, "audio.f32")
    try:
        log("Extracting audio track {}".format(position + 1))
        media.extract_audio(job["file_in"], audio_file, position, stream)
        if os.path.getsize(audio_file) < stt.RATE:
            return None, []
        audio = np.memmap(audio_file, dtype=np.float32, mode="r")
        progress(2)

        os.makedirs(job["model_dir"], exist_ok=True)
        with open(os.path.join(job["model_dir"], ".lock"), "w") as lock:
            # Parallel workers would only fight over the same CPU cores and several GB of memory.
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log("Waiting for another worker to finish its transcription")
                fcntl.flock(lock, fcntl.LOCK_EX)

            engine = stt.Engine(job["model_dir"], job["threads"], log, lambda x: progress(10 + 60 * x))
            regions = engine.speech_regions(audio)
            log("Speech found: {:.0f}s of {:.0f}s".format(sum(e - s for s, e in regions), len(audio) / stt.RATE))
            if not regions:
                return None, []
            progress(5)
            language, confidence = engine.detect_language(audio, regions)
            log("Spoken language: {} ({:.0%})".format(language, confidence))
            progress(10)
            words = engine.english_words(audio, language, regions, job["transcription_model"], job["translation_model"])
            engine.unload()
        return language, words
    finally:
        if os.path.exists(audio_file):
            os.remove(audio_file)
            log("Extracted audio deleted")


def caption_video(job, info, cues, work_dir):
    source, destination = job["file_in"], job["file_out"]
    position, stream = media.main_video(info)

    if job["mode"] == "burn":
        blocker, hdr = media.burn_blocker(source, position, stream)
        if blocker is None:
            width, height = media.display_size(stream)
            is_hdr = stream.get("color_transfer") in ("smpte2084", "arib-std-b67")
            with open(os.path.join(work_dir, "captions.ass"), "w", encoding="utf-8") as f:
                f.write(captions.to_ass(cues, width, height, job["caption_size"], is_hdr))
            shutil.copytree(os.path.join(HERE, "fonts"), os.path.join(work_dir, "fonts"))
            log("Burning captions into the picture")
            try:
                media.burn(source, destination, info, position, stream, hdr, work_dir, job["quality"], job["preset"],
                           job["threads"], lambda x: progress(70 + 29 * x))
                media.verify(info, destination)
                return "burned"
            except media.MediaError as e:
                blocker = str(e)
        log("Cannot burn captions: {}\nAdding them as a subtitle track instead".format(blocker))

    srt = os.path.join(work_dir, "captions.srt")
    with open(srt, "w", encoding="utf-8") as f:
        f.write(captions.to_srt(cues))
    try:
        media.embed(source, destination, info, srt, lambda x: progress(70 + 29 * x))
        media.verify(info, destination)
        return "embedded"
    except media.MediaError as e:
        log("Cannot add a subtitle track: {}\nThe video stays as it is; the captions are saved as an .srt file".format(e))
        if os.path.exists(destination):
            os.remove(destination)
        return "srt_only"


def main():
    job = json.loads(sys.argv[1])
    # Let "finally" blocks delete temporary files when Unmanic stops the worker.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    info = media.probe(job["file_in"])
    if media.is_marked(info):
        return finish(job, "already_done")
    if media.main_video(info)[1] is None or media.main_audio(info)[1] is None:
        return finish(job, "no_audio")

    if not job["threads"]:
        from lib import stt
        job["threads"] = stt.cpu_threads()
    if "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = os.path.join(job["model_dir"], ".huggingface")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    with tempfile.TemporaryDirectory(prefix="captain_caption-", dir=os.path.dirname(job["file_out"])) as work_dir:
        language, words = transcribe(job, info, work_dir)
        line_chars = captions.ass_style(*media.display_size(media.main_video(info)[1]), job["caption_size"])[2]
        cues = captions.build_cues(words, line_chars)
        if not cues:
            return finish(job, "no_speech")
        log("{} captions created".format(len(cues)))
        progress(70)
        outcome = "srt" if job["mode"] == "srt" else caption_video(job, info, cues, work_dir)

    if job["save_srt"] or outcome in ("srt", "srt_only"):
        with open(job["srt_file"], "w", encoding="utf-8") as f:
            f.write(captions.to_srt(cues))
    progress(100)
    finish(job, outcome, language=language)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        traceback.print_exc()
        # A non-zero exit makes Unmanic fail the task and keep the original file.
        sys.exit("English captions failed: {}".format(error))
