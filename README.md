# Captain Caption

An Unmanic plugin that gives every video English captions, whatever language it speaks. CPU only.

scan library → pick a video → extract audio → detect language → English captions → burn in → replace the source → delete the audio

## Install

1. Pick one way:
   - **By URL (gets updates):** Unmanic → **Plugins** → **Add new** → **Add repository**, paste the address of this repository's `repo.json` (`https://raw.githubusercontent.com/Smig0l/Captain-captions/main/repo.json`), save, then install *Captain Caption* from the list.
   - **From file:** Unmanic → **Plugins** → install from file → the zip in `captain_caption/`.

   The Python packages are installed at the same time, which takes a minute or two.
2. **Settings → Library** → your library → add *Captain Caption* and open its settings.
3. Try it on **copies** of a few videos first: burned-in captions cannot be removed.

Needs Linux (the official Docker image is fine), about 5 GB of disk for the models and about 4 GB of free RAM.

## Captions and output

*Captions* setting:

| Choice | Video |
|---|---|
| Burn into the picture (default) | Re-encoded, captions always visible |
| Subtitle track | Not re-encoded, captions can be switched off |
| Only an `.en.srt` file | Untouched |

*Output folder*: empty (default) means the source's own folder, so the result replaces the source. With another folder, results go there under the same name and subfolders, and the source is kept. A file already there that this plugin did not make is never overwritten; the task fails instead.

If you first choose only `.srt` and later switch to burning or a subtitle track, those files are processed again.

## Models

| Speech | Text | Timing |
|---|---|---|
| English | Parakeet TDT 0.6B v3 | Parakeet word timestamps |
| 24 European languages | Canary 1B v2 | Parakeet word timestamps of the original speech |
| Everything else (Japanese, Chinese, Arabic…) | Whisper large-v3 | Whisper segments snapped to detected speech |

Whisper large-v3 also detects the language, from several places in the file. Both model choices can be changed to Whisper in the settings.

Why these: Parakeet cannot translate. Canary scores higher than Whisper large-v3 for most European languages into English ([paper](https://arxiv.org/abs/2509.14128), table 14) but gives no word timestamps for translations. Whisper covers the other languages, but its word timestamps are unreliable when translating. Whisper large-v3-turbo is left out because it was not trained to translate.

Models are stored in `<Unmanic config>/.unmanic/userdata/captain_caption/models`, or the folder you choose, and are used offline afterwards. If Hugging Face limits the download, set an `HF_TOKEN` environment variable on the container.

## Choosing which files are processed

**By codec, built in.** *Only process these video codecs*: `h265` processes only H.265/HEVC; `h265,h264` both; empty means all. *File extensions to process* works the same way.

**By title, built in.** *Only process these titles*, one pattern per line; a file needs to match one of them, empty means all. Upper and lower case are the same, `*` is anything, `?` is one character, and `[ ]` are ordinary characters.

| Pattern | Matches |
|---|---|
| `*matrix*` | every file with "matrix" in its name |
| `The Office S0?E*` | The Office, seasons 1 to 9 |
| `Breaking Bad/*` | everything in the library's `Breaking Bad` folder |
| `matrix` | only a file named exactly "matrix", with any extension |

A pattern with a `/` is compared with the path inside the library, any other with the file name. Codec, extension and title filters must all agree.

**By anything else, with the official plugins** (Settings → Plugins): *Limit library search by file extension*, *Ignore files under size*, *Ignore video files under resolution limit*, *Path Ignore*. None of them can select "only H.265", which is why that filter is built in.

In the library's plugin flow, under *Library Management - File test*, put those filters **above** Captain Caption and leave options such as "add all matching files" **off**. Unmanic stops at the first plugin that says yes or no.

## Never processed twice

- A marker, `[unmanic:captain_caption]`, is added to the file's comment tag. It survives moving, renaming and reinstalling Unmanic.
- A history database covers files that were left unchanged (no speech, no audio) and MPEG files (`.ts`, `.m2ts`, `.mpg`), which cannot store the marker. It recognises renamed files, but not ones copied without their original date.

To caption a file again, restore the original. For an unchanged file, delete `history.db` in `userdata/captain_caption`.

## When burning in is not possible

- Dolby Vision and HDR10+ would lose their metadata, so captions become a selectable subtitle track instead.
- If the container cannot hold a subtitle track either (`.avi`, `.ts`, `.wmv`…), the video is left alone and an `.en.srt` is saved next to it.
- If anything fails, the task fails and the original stays.

## Good to know

- Burning in re-encodes the picture. Audio, other subtitles and chapters are copied. Data tracks such as GoPro telemetry are dropped.
- The codec stays the same where possible. Exceptions: MPEG-4/DivX in `.avi` becomes H.264, `.wmv` uses WMV2, and codecs without an encoder become H.264.
- One language is assumed per file: the dominant one. Short scenes in another language may be captioned wrongly.
- Captions follow the default audio track; commentary tracks are skipped.
- `.srt` files are not returned from linked remote Unmanic installations.
- A failed file stays blocked until you remove it from Unmanic's completed tasks.

## Publishing

The repository must be public: Unmanic's servers read `repo.json`, not your own machine.

```
python3 build.py Smig0l/Captain-captions
git add -A && git commit -m "Release" && git push
```

For an update, raise `version` in `source/captain_caption/info.json`, add a line to `changelog.md`, and run the same commands.
