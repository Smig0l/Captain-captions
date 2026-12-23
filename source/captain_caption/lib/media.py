"""ffprobe / ffmpeg helpers and the "already processed" bookkeeping."""
import json
import os
import re
import sqlite3
import subprocess
import unicodedata

# Written to the "comment" tag, the one global tag nearly every container keeps.
MARKER = "[unmanic:captain_caption]"
OLD_MARKER = "[unmanic:english_captions]"      # written before the plugin was renamed
# MPEG streams have no global tags; those files are recognised by the history database alone.
UNTAGGED = {"ts", "m2ts", "mts", "mpg", "mpeg", "vob"}

# Containers that can hold a text subtitle track.
TEXT_SUBTITLE_CODEC = {"mkv": "srt", "webm": "webvtt", "mp4": "mov_text", "m4v": "mov_text", "mov": "mov_text"}
CODEC_ALIASES = {"h265": "hevc", "x265": "hevc", "h.265": "hevc", "x264": "h264", "h.264": "h264", "avc": "h264",
                 "mpeg2": "mpeg2video", "divx": "mpeg4", "xvid": "mpeg4"}
ENCODERS = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1", "vp8": "libvpx-vp9", "vp9": "libvpx-vp9"}
CRF = {
    "libx264":    {"high": 17, "balanced": 20, "small": 23},
    "libx265":    {"high": 18, "balanced": 21, "small": 24},
    "libsvtav1":  {"high": 20, "balanced": 26, "small": 32},
    "libvpx-vp9": {"high": 22, "balanced": 28, "small": 33},
}
SVT_PRESET = {"slow": 4, "medium": 6, "fast": 8, "veryfast": 10}
VP9_SPEED = {"slow": 1, "medium": 2, "fast": 4, "veryfast": 5}
PIX_FMTS = {"yuv420p", "yuv422p", "yuv444p", "yuv420p10le", "yuv422p10le", "yuv444p10le"}


class MediaError(RuntimeError):
    pass


def probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-of", "json", "-show_format", "-show_streams", path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    if result.returncode != 0:
        raise MediaError("ffprobe failed: {}".format(result.stderr.strip()[-500:]))
    return json.loads(result.stdout)


def tags(item):
    return {k.lower(): v for k, v in (item.get("tags") or {}).items()}


def is_marked(info):
    comment = tags(info.get("format", {})).get("comment", "")
    return MARKER in comment or OLD_MARKER in comment


def streams(info, kind):
    return [s for s in info.get("streams", []) if s.get("codec_type") == kind]


def main_video(info):
    """Return (position among video streams, stream), ignoring cover art."""
    for position, stream in enumerate(streams(info, "video")):
        if not (stream.get("disposition") or {}).get("attached_pic"):
            return position, stream
    return None, None


def main_audio(info):
    """Return (position among audio streams, stream) of the track a player would play."""
    candidates = []
    for position, stream in enumerate(streams(info, "audio")):
        disposition = stream.get("disposition") or {}
        secondary = (disposition.get("comment") or disposition.get("visual_impaired")
                     or "commentary" in tags(stream).get("title", "").lower())
        candidates.append((bool(secondary), not disposition.get("default"), position, stream))
    if not candidates:
        return None, None
    best = min(candidates, key=lambda c: c[:3])
    return best[2], best[3]


def codec_allowed(info, codecs):
    """codecs: comma separated names such as "h265, h264"; empty allows everything."""
    wanted = {c.strip().lower() for c in codecs.split(",") if c.strip()}
    video = main_video(info)[1] or {}
    return not wanted or video.get("codec_name") in {CODEC_ALIASES.get(c, c) for c in wanted}


def title_allowed(relative_path, patterns):
    """
    patterns: one per line, * = anything, ? = one character, case ignored; empty allows everything.
    Compared with the file name, with or without extension, or with the path inside the library
    when the pattern contains a slash. Brackets are literal: "[1080p]" is common in file names.
    """
    def normal(text):
        return unicodedata.normalize("NFC", text).casefold()

    path = normal(relative_path.replace(os.sep, "/"))
    name = path.rsplit("/", 1)[-1]
    wanted = [normal(p.strip()) for p in patterns.splitlines() if p.strip()]
    for pattern in wanted:
        regex = re.escape(pattern.lstrip("/")).replace(r"\*", ".*").replace(r"\?", ".")
        subject = path if "/" in pattern else name
        if any(re.fullmatch(regex, s, re.DOTALL) for s in (subject, os.path.splitext(subject)[0])):
            return True
    return not wanted


def has_english_subtitles(info):
    return any(tags(s).get("language", "").lower() in ("en", "eng") for s in streams(info, "subtitle"))


def duration(info):
    try:
        return float(info["format"]["duration"])
    except (KeyError, ValueError):
        return 0.0


# ---------------------------------------------------------------- history

class History:
    """
    Remembers finished files that carry no marker (no speech, no audio) and spares an
    ffprobe on every scan for the ones that do. Files are recognised by size and nanosecond mtime
    rather than by path, so renaming or moving one does not cause it to be processed again.
    """

    def __init__(self, profile_directory):
        self.path = os.path.join(profile_directory, "history.db")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, status TEXT)")
        return db

    def get(self, path):
        stat = os.stat(path)
        db = self._connect()
        try:
            row = db.execute("SELECT status FROM files WHERE size=? AND mtime=?",
                             (stat.st_size, stat.st_mtime_ns)).fetchone()
        finally:
            db.close()
        return row[0] if row else None

    def set(self, path, status):
        stat = os.stat(path)
        db = self._connect()
        try:
            with db:
                db.execute("REPLACE INTO files VALUES (?,?,?,?)", (path, stat.st_size, stat.st_mtime_ns, status))
        finally:
            db.close()


# ---------------------------------------------------------------- ffmpeg

def run_ffmpeg(args, total=0.0, on_progress=None, cwd=None):
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-progress", "pipe:1", *args]
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace")
    messages = []
    for line in process.stdout:
        line = line.strip()
        match = re.match(r"out_time_us=(\d+)$", line)
        if match:
            if on_progress and total:
                on_progress(min(1.0, int(match.group(1)) / 1e6 / total))
        elif not re.match(r"[a-z0-9_]+=\s*\S*$", line):
            messages = (messages + [line])[-20:]
    if process.wait() != 0:
        raise MediaError("ffmpeg failed:\n" + "\n".join(messages))


def extract_audio(source, destination, position, stream):
    """
    Decode one track to 16 kHz mono float samples, the input format of all three models.
    Sample 0 is time 0 of the *file*: a late starting track or a gap becomes silence, so
    timestamps measured on the audio are valid on the video.
    """
    filters = []
    if str(stream.get("channel_layout", "")).startswith(("5.1", "7.1")):
        # Film dialogue sits in the centre channel; favour it over music and effects.
        filters.append("pan=mono|c0=0.8*FC+0.2*FL+0.2*FR")
    filters.append("aresample=16000:async=1:first_pts=0")
    run_ffmpeg(["-i", source, "-map", "0:a:{}".format(position), "-af", ",".join(filters),
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_f32le", "-f", "f32le", destination])


def extension_of(path):
    return os.path.splitext(path)[1][1:].lower()


def pick_encoder(codec, extension):
    """Same codec as the source, unless there is no encoder for it or the container cannot hold the result."""
    if extension in ("mpg", "mpeg", "vob"):
        return "mpeg2video"
    if extension in ("wmv", "asf"):
        return "wmv2"
    if extension == "webm":
        return "libsvtav1" if codec == "av1" else "libvpx-vp9"
    if extension in ("avi", "flv"):
        return "libx264"
    return ENCODERS.get(codec, "libx264")


def display_size(stream):
    """Frame size as shown: rotation applied, anamorphic pixels made square."""
    width, height = int(stream["width"]), int(stream["height"])
    try:
        num, den = (int(n) for n in stream.get("sample_aspect_ratio", "1:1").split(":"))
        if num and den:
            width = round(width * num / den)
    except ValueError:
        pass
    for side in stream.get("side_data_list", []):
        if abs(int(float(side.get("rotation", 0)))) % 180 == 90:
            width, height = height, width
    return width, height


def burn_blocker(path, position, stream):
    """Reason why re-encoding would damage the picture, or None. Also returns HDR10 static metadata."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-of", "json", "-select_streams", "v:{}".format(position),
         "-read_intervals", "%+#1", "-show_frames", path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        frames = json.loads(result.stdout or "{}").get("frames") or [{}]
    except ValueError:
        frames = [{}]
    side_data = stream.get("side_data_list", []) + frames[0].get("side_data_list", [])
    names = " ".join(str(s.get("side_data_type", "")) for s in side_data)
    if "DOVI" in names or "Dolby Vision" in names:
        return "Dolby Vision metadata would be lost", {}
    if "2094-40" in names or "HDR10+" in names:
        return "HDR10+ metadata would be lost", {}
    hdr = {}
    for side in side_data:
        if side.get("side_data_type") == "Mastering display metadata" and "red_x" in side:
            def value(key, scale):
                num, den = side[key].split("/")
                return round(int(num) / int(den) * scale)
            hdr["master-display"] = "G({},{})B({},{})R({},{})WP({},{})L({},{})".format(
                *(value(c + a, 50000) for c in ("green_", "blue_", "red_", "white_point_") for a in "xy"),
                value("max_luminance", 10000), value("min_luminance", 10000))
        elif side.get("side_data_type") == "Content light level metadata":
            hdr["max-cll"] = "{},{}".format(side.get("max_content", 0), side.get("max_average", 0))
    return None, hdr


def _common_output(info, extension):
    comment = tags(info["format"]).get("comment", "")
    args = ["-metadata", "comment={}".format((comment + " " + MARKER).strip()), "-max_muxing_queue_size", "4096"]
    if extension in ("mp4", "m4v", "mov"):
        args += ["-movflags", "+faststart"]
    return args


def burn(source, destination, info, position, stream, hdr, work_dir, quality, preset, threads, on_progress):
    """Render captions.ass (in work_dir) onto the picture. Every other stream is copied untouched."""
    extension = extension_of(source)
    encoder = pick_encoder(stream.get("codec_name"), extension)
    filters = []
    if stream.get("field_order") in ("tt", "bb", "tb", "bt"):
        filters.append("bwdif=mode=send_frame")
    # Relative names: no path ever needs escaping inside the filter graph.
    filters.append("ass=captions.ass:fontsdir=fonts:original_size={}x{}".format(*display_size(stream)))

    v = ":v:{}".format(position)
    args = ["-i", source, "-map", "0", "-map", "-0:d", "-ignore_unknown", "-c", "copy",
            "-filter" + v, ",".join(filters), "-c" + v, encoder,
            "-fps_mode" + v, "passthrough", "-threads" + v, str(threads)]
    pix_fmt = stream.get("pix_fmt")
    if pix_fmt not in PIX_FMTS:
        pix_fmt = "yuv420p"
    if encoder in CRF:
        args += ["-crf" + v, str(CRF[encoder][quality])]
    if encoder in ("mpeg2video", "wmv2"):
        pix_fmt = "yuv420p"
        args += ["-q" + v, str({"high": 2, "balanced": 4, "small": 6}[quality])]
    elif encoder == "libsvtav1":
        pix_fmt = "yuv420p10le" if "10" in pix_fmt else "yuv420p"
        args += ["-preset" + v, str(SVT_PRESET[preset])]
    elif encoder == "libvpx-vp9":
        args += ["-b" + v, "0", "-deadline" + v, "good", "-cpu-used" + v, str(VP9_SPEED[preset]), "-row-mt" + v, "1"]
    else:
        args += ["-preset" + v, preset]
        if extension == "avi":
            args += ["-bf" + v, "0"]      # AVI cannot store the timestamps B-frames need
    if encoder == "libx265":
        params = ["log-level=error", "pools={}".format(threads)]
        if hdr:
            params += ["hdr10=1", "repeat-headers=1"] + ["{}={}".format(k, x) for k, x in hdr.items()]
        args += ["-x265-params" + v, ":".join(params)]
        if extension in ("mp4", "m4v", "mov"):
            args += ["-tag" + v, "hvc1"]
    args += ["-pix_fmt" + v, pix_fmt]
    for option, key in (("-color_primaries", "color_primaries"), ("-color_trc", "color_transfer"),
                        ("-colorspace", "color_space"), ("-color_range", "color_range")):
        if stream.get(key) not in (None, "unknown", "reserved", "gbr"):
            args += [option + v, stream[key]]
    run_ffmpeg(args + _common_output(info, extension) + [destination], duration(info), on_progress, cwd=work_dir)


def embed(source, destination, info, srt, on_progress):
    """Add the captions as a selectable default track. Nothing is re-encoded."""
    extension = extension_of(source)
    if extension not in TEXT_SUBTITLE_CODEC:
        raise MediaError(".{} files cannot hold a text subtitle track".format(extension))
    s = ":s:{}".format(len(streams(info, "subtitle")))
    args = ["-i", source, "-i", srt, "-map", "0", "-map", "-0:d", "-map", "1:0", "-ignore_unknown", "-c", "copy",
            "-c" + s, TEXT_SUBTITLE_CODEC[extension], "-metadata:s" + s, "language=eng",
            "-metadata:s" + s, "title=English (AI captions)", "-disposition" + s, "default"]
    run_ffmpeg(args + _common_output(info, extension) + [destination], duration(info), on_progress)


def verify(info, destination):
    """The result is about to replace the user's file: refuse anything truncated or incomplete."""
    result = probe(destination)
    for kind in ("video", "audio"):
        if len(streams(result, kind)) != len(streams(info, kind)):
            raise MediaError("Output check failed: number of {} streams changed".format(kind))
    expected = duration(info)
    if expected and duration(result) < expected - max(2.0, expected * 0.005):
        raise MediaError("Output check failed: {:.1f}s instead of {:.1f}s".format(duration(result), expected))
    if extension_of(destination) not in UNTAGGED and not is_marked(result):
        raise MediaError("Output check failed: the processed marker is missing")
