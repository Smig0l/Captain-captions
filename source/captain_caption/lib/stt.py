"""
Speech to English text on the CPU.

Which model does what follows the model cards:
  * Parakeet TDT 0.6B v3 - best word timestamps, 25 European languages, cannot translate.
  * Canary 1B v2         - best X->English translation for those languages, but gives no word
                           timestamps when translating and has to be told the source language.
  * Whisper large-v3     - ~99 languages, language detection, translation. (The turbo variant
                           is not used: it was not trained to translate.)
"""
import gc
import os

import numpy as np

from lib.captions import PAUSE, Word, ends_sentence, sentences, split_long, spread, spread_sentences

RATE = 16000
# A few sentences of context translate as well as or better than isolated ones (FLEURS it: chrF 60 vs 57).
MAX_PASSAGE = 20.0      # seconds
PASSAGE_PAUSE = 1.0     # a longer silence separates passages
CANARY_LANGUAGES = {"bg", "hr", "cs", "da", "nl", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt", "pl",
                    "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk"}

# Pinned: later ONNX exports need a newer onnx-asr than the pinned one.
MODELS = {
    "whisper-large-v3":     ("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478",
                             ["config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"]),
    "parakeet-tdt-0.6b-v3": ("istupakov/parakeet-tdt-0.6b-v3-onnx", "96a516af41686ac16739edcdf3f3292d8cab5789",
                             ["config.json", "vocab.txt", "nemo128.onnx", "*.int8.onnx"]),
    "canary-1b-v2":         ("istupakov/canary-1b-v2-onnx", "7a5091cce4a32c051058999c6316c2376f81bd08",
                             ["config.json", "vocab.txt", "*.int8.onnx"]),
}


def cpu_threads():
    """CPUs this process may really use, honouring container limits."""
    count = len(os.sched_getaffinity(0))
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return count


def _seconds(sample):
    return sample / RATE


class Engine:
    def __init__(self, model_dir, threads, log, progress):
        self.model_dir = model_dir
        self.threads = threads
        self.log = log
        self.progress = progress      # called with 0..1
        self._name = None
        self._model = None

    # ------------------------------------------------------------ models

    def _path(self, name):
        """Download once, then always use the copy on disk without contacting the internet."""
        repo, revision, patterns = MODELS[name]
        path = os.path.join(self.model_dir, name)
        complete = os.path.join(path, ".complete")
        if os.path.exists(complete):
            with open(complete) as f:
                if f.read() == revision:
                    return path
        self.log("Downloading model {} (first use only) to {}".format(name, path))
        from huggingface_hub import snapshot_download
        snapshot_download(repo, revision=revision, allow_patterns=patterns, local_dir=path)
        with open(complete, "w") as f:
            f.write(revision)
        return path

    def _load(self, name):
        """Only one model is held in memory at a time."""
        if self._name == name:
            return self._model
        self.unload()
        path = self._path(name)
        self.log("Loading {}".format(name))
        if name == "whisper-large-v3":
            from faster_whisper import WhisperModel
            model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=self.threads)
        else:
            import onnx_asr
            import onnxruntime
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = self.threads
            model = onnx_asr.load_model("nemo-" + name, path=path, quantization="int8", sess_options=options,
                                        providers=["CPUExecutionProvider"])
        self._name, self._model = name, model
        return model

    def unload(self):
        self._name = self._model = None
        gc.collect()

    # ------------------------------------------------------------ analysis

    @staticmethod
    def speech_regions(audio):
        """[(start, end)] in seconds of everything that sounds like speech (Silero VAD), unpadded."""
        from faster_whisper.vad import get_speech_timestamps
        regions = []
        # Ten minute blocks keep memory flat on long films.
        block = 600 * RATE
        for offset in range(0, len(audio), block):
            for r in get_speech_timestamps(np.array(audio[offset:offset + block]), min_silence_duration_ms=250,
                                           speech_pad_ms=0, min_speech_duration_ms=100):
                start, end = _seconds(offset + r["start"]), _seconds(offset + min(r["end"], len(audio) - offset))
                if regions and start - regions[-1][1] < 0.1:
                    regions[-1] = (regions[-1][0], end)
                else:
                    regions.append((start, end))
        return regions

    def detect_language(self, audio, regions):
        """
        Vote over windows of pure speech spread across the whole file: an intro song or a
        foreign line in the first 30 seconds must not decide for a two hour film.
        """
        model = self._load("whisper-large-v3")
        speech = [(int(s * RATE), int(e * RATE)) for s, e in regions]
        total = sum(e - s for s, e in speech)
        window = 30 * RATE
        count = max(1, min(7, total // window))
        votes, order = {}, sorted(range(count), key=lambda i: (i % 2, i))
        for done, i in enumerate(order, 1):
            skip = int((total - window) * (i + 0.5) / count) if total > window else 0
            pieces, need = [], window
            for s, e in speech:
                if skip >= e - s:
                    skip -= e - s
                    continue
                piece = audio[s + skip:min(e, s + skip + need)]
                pieces.append(piece)
                need -= len(piece)
                skip = 0
                if need <= 0:
                    break
            _, _, probabilities = model.detect_language(np.concatenate(pieces))
            for language, probability in probabilities:
                votes[language] = votes.get(language, 0.0) + probability
            best = max(votes, key=votes.get)
            if done >= 3 and votes[best] / done > 0.9:
                break
        return best, votes[best] / done

    # ------------------------------------------------------------ transcription

    def _parakeet_words(self, audio, regions, share):
        """Every spoken word in its own language, with start and end times."""
        model = self._load("parakeet-tdt-0.6b-v3").with_timestamps()
        chunks = []
        for start, end in regions:
            # Give the model context: up to 30 s per chunk, cut only where nobody speaks.
            while end - start > 30:
                chunks.append([start, start + 30])
                start += 30
            if chunks and end - chunks[-1][0] <= 30 and start - chunks[-1][1] < 2:
                chunks[-1][1] = end
            else:
                chunks.append([start, end])
        words = []
        for i, (start, end) in enumerate(chunks):
            left = max(start - 0.3, chunks[i - 1][1] if i else 0.0)
            right = min(end + 0.3, chunks[i + 1][0] if i + 1 < len(chunks) else _seconds(len(audio)))
            result = model.recognize(np.array(audio[int(left * RATE):int(right * RATE)]))
            words += self._words_from_tokens(result, left, right)
            self.progress(share * (i + 1) / len(chunks))
        return words

    @staticmethod
    def _words_from_tokens(result, offset, limit):
        tokens, starts, ends = result.tokens or [], result.timestamps or [], result.end_timestamps
        words = []
        for i, token in enumerate(tokens):
            start = offset + starts[i]
            if ends is not None:
                end = offset + ends[i]
            else:
                end = min(start + 0.24, offset + starts[i + 1] if i + 1 < len(tokens) else limit)
            text = token.strip()
            if token.startswith(" ") or not words:
                if text:
                    words.append(Word(start, end, text))
            elif text:
                last = words[-1]
                # Punctuation is not spoken: it must not stretch the word.
                spoken = any(c.isalnum() for c in text)
                words[-1] = Word(last.start, max(last.end, end) if spoken else last.end, last.text + text)
        return [w for w in words if any(c.isalnum() for c in w.text)]

    def _canary(self, audio, language, words, base):
        """Translate passage by passage; the timing stays that of the source speech."""
        model = self._load("canary-1b-v2")

        def fits(group):
            return group[-1].end - group[0].start <= MAX_PASSAGE

        units = []
        for sentence in sentences(words, pause=PASSAGE_PAUSE):
            for part in split_long(sentence, fits):
                previous = units[-1] if units else None
                if previous and part[0].start - previous[-1].end < PASSAGE_PAUSE and fits(previous + part):
                    previous.extend(part)
                else:
                    units.append(list(part))
        output = []
        for i, unit in enumerate(units):
            start, end = unit[0].start, unit[-1].end
            before = units[i - 1][-1].end if i else 0.0
            after = units[i + 1][0].start if i + 1 < len(units) else _seconds(len(audio))
            left = max(start - 0.3, (before + start) / 2 if before < start else start)
            right = min(end + 0.3, (end + after) / 2 if after > end else end)
            clip = np.array(audio[int(left * RATE):int(right * RATE)])
            text = model.recognize(clip, language=language, target_language="en").strip()
            if len(text) > 40 + 35 * (end - start):
                self.log("Dropped a runaway translation at {:.1f}s".format(start))
            elif text:
                output += spread_sentences(text, unit)
            self.progress(base + (1 - base) * (i + 1) / len(units))
        return output

    def _whisper(self, audio, language, regions):
        model = self._load("whisper-large-v3")
        translate = language != "en"
        segments, _ = model.transcribe(
            np.asarray(audio), language=language, task="translate" if translate else "transcribe", beam_size=5,
            # Stops one bad line from being repeated for minutes.
            condition_on_previous_text=False,
            vad_filter=True,
            # Whisper sometimes writes a whole 30 s window without punctuation, which ruins caption
            # breaks. A punctuated example, repeated for every window, prevents it.
            hotwords=None if translate else "Hello, and welcome. Let's begin, shall we?",
            # Word times come from cross-attention, which follows the audio only when the text is in
            # the same language. Translations use segment times snapped to the detected speech.
            word_timestamps=not translate)
        total = _seconds(len(audio))
        words, last = [], 0.0
        for segment in segments:
            if translate:
                # No speech under a segment means Whisper made it up (music, noise): drop it.
                voiced = self._snap(max(segment.start, last), segment.end, regions)
                if voiced and segment.text.strip():
                    words += spread(segment.text, voiced)
                    last = voiced[-1].end
            else:
                words += [Word(float(w.start), float(w.end), w.word.strip()) for w in segment.words if w.word.strip()]
            self.progress(min(1.0, segment.end / total))
        return words if translate else self._join_first_words(words, regions)

    @staticmethod
    def _join_first_words(words, regions):
        """
        Whisper hears the audio with long silences cut out, so the first word of a sentence can end
        up on the wrong side of a cut, seconds too early. Move such words to where speech resumes.
        """
        for i in range(len(words) - 1):
            word, following = words[i], words[i + 1]
            starts_sentence = i == 0 or ends_sentence(words[i - 1].text)
            if not starts_sentence or ends_sentence(word.text) or following.start - word.end < PAUSE:
                continue
            resumes = [s for s, _ in regions if word.end < s < following.start + 0.5]
            if resumes:
                words[i] = Word(min(resumes[-1], following.start), following.start, word.text)
        return words

    @staticmethod
    def _snap(start, end, regions):
        """The stretches of real speech a Whisper segment covers."""
        voiced = []
        for r_start, r_end in regions:
            overlap = min(end, r_end) - max(start, r_start)
            if overlap <= 0:
                continue
            if overlap < min(0.3, 0.5 * (r_end - r_start)):
                continue          # just brushes a neighbour's speech
            left = r_start if abs(r_start - start) < 0.5 else max(start, r_start)
            right = r_end if abs(r_end - end) < 0.5 else min(end, r_end)
            voiced.append(Word(left, right, ""))
        return voiced

    def english_words(self, audio, language, regions, transcription_model, translation_model):
        """Timed English words for the whole recording."""
        if language == "en" and transcription_model == "parakeet":
            return self._parakeet_words(audio, regions, 1.0)
        if language in CANARY_LANGUAGES and translation_model == "canary":
            words = self._parakeet_words(audio, regions, 0.3)
            return self._canary(audio, language, words, 0.3)
        return self._whisper(audio, language, regions)
