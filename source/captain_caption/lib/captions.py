"""Turns timed words into readable captions, and captions into SRT / ASS."""
import re
from collections import namedtuple

Word = namedtuple("Word", "start end text")
Cue = namedtuple("Cue", "start end text")

LINE_CHARS = 42       # usual broadcast / streaming limits
MAX_LINES = 2
MAX_SECONDS = 7.0
MIN_SECONDS = 1.0
CHARS_PER_SECOND = 20.0
PAUSE = 0.7           # silence that always starts a new caption
LINGER = 0.25         # keep the text up slightly after the last word
GAP = 0.04

SENTENCE_END = re.compile(r"""[.!?…。！？]["'”’)\]]*$""")
ABBREVIATION = re.compile(r"^(?:Mr|Mrs|Ms|Dr|St|Prof|Sr|Jr|vs|etc|[A-Z])\.$")
# Phrases usually begin with these, so breaking in front of them reads naturally.
CONNECTORS = set("and but or so because that which who when where while if as than to for with from in on at by of "
                 "into about after before until".split())
CLAUSE_END = re.compile(r"[,;:–—]$")


def ends_sentence(text):
    return bool(SENTENCE_END.search(text)) and not ABBREVIATION.match(text)


def join(words):
    return " ".join(w.text for w in words)


def split_long(words, fits):
    """Recursively halve a run of words, preferring pauses, then punctuation, near the middle."""
    if len(words) < 2 or fits(words):
        return [words]
    total = len(join(words))
    best, best_score, seen = 1, None, 0
    for i in range(1, len(words)):
        seen += len(words[i - 1].text) + 1
        score = 2.0 * abs(seen / total - 0.5)
        score -= min(words[i].start - words[i - 1].end, 1.0)
        if ends_sentence(words[i - 1].text):
            score -= 0.8
        elif CLAUSE_END.search(words[i - 1].text):
            score -= 0.4
        elif words[i].text.lower() in CONNECTORS and words[i - 1].text.lower() not in CONNECTORS:
            score -= 0.3
        if best_score is None or score < best_score:
            best, best_score = i, score
    return split_long(words[:best], fits) + split_long(words[best:], fits)


def sentences(words, pause):
    """Group words into sentences; a long pause also ends one."""
    groups = []
    for word in words:
        if groups and not ends_sentence(groups[-1][-1].text) and word.start - groups[-1][-1].end < pause:
            groups[-1].append(word)
        else:
            groups.append([word])
    return groups


def spread(text, words):
    """
    Lay a translation over the timing of the source words it came from. Speech pauses are kept,
    so when a long sentence needs several captions each one appears with its part of the speech.
    """
    translated = text.split()
    voiced = [(w.start, max(w.end, w.start + 0.01)) for w in words]
    total = sum(e - s for s, e in voiced)
    chars = sum(len(t) for t in translated)

    def at(fraction, is_end):
        target = fraction * total
        for start, end in voiced:
            if target < end - start or (is_end and target <= end - start + 1e-6):
                return start + target
            target -= end - start
        return voiced[-1][1]

    result, seen = [], 0
    for token in translated:
        start = at(seen / chars, False)
        seen += len(token)
        result.append(Word(start, max(start, at(seen / chars, True)), token))
    return result


def spread_sentences(text, words):
    """
    spread(), but anchored at every sentence when source and translation have the same number of
    them, so a passage translated as a whole for context keeps its sentence timing.
    """
    source = sentences(words, float("inf"))
    target = sentences([Word(0, 0, t) for t in text.split()], float("inf"))
    if len(source) != len(target):
        return spread(text, words)
    return [word for s, t in zip(source, target) for word in spread(join(t), s)]


def wrap(text, limit):
    if len(text) <= limit:
        return text
    words = text.split()
    options = [(" ".join(words[:i]), " ".join(words[i:])) for i in range(1, len(words))]
    if not options:
        return text
    top, bottom = min(options, key=lambda o: (max(len(o[0]), len(o[1])), len(o[0]) > len(o[1])))
    return top + "\n" + bottom


def build_cues(words, line_chars=LINE_CHARS):
    """Words (sorted by time) -> captions whose start is exactly the start of their first word."""
    def fits(group):
        text = join(group)
        return (len(text) <= line_chars * MAX_LINES and group[-1].end - group[0].start <= MAX_SECONDS
                and max(len(line) for line in wrap(text, line_chars).split("\n")) <= line_chars)

    groups = []
    for sentence in sentences(words, PAUSE):
        for part in split_long(sentence, fits):
            previous = groups[-1] if groups else None
            # Join short neighbours ("Yes." "I know.") instead of flashing them one by one.
            if (previous and part[0].start - previous[-1].end < 0.3
                    and len(join(previous + part)) <= line_chars and fits(previous + part)):
                previous.extend(part)
            else:
                groups.append(list(part))

    cues = []
    for i, group in enumerate(groups):
        text = join(group)
        start = group[0].start
        end = max(group[-1].end + LINGER, start + MIN_SECONDS, start + min(len(text) / CHARS_PER_SECOND, MAX_SECONDS))
        if i + 1 < len(groups):
            end = min(end, groups[i + 1][0].start - GAP)
        cues.append(Cue(start, max(end, start + 0.1), wrap(text, line_chars)))
    return cues


def _clock(seconds, separator, digits):
    unit = 10 ** digits
    ticks = max(0, round(seconds * unit))
    s, fraction = divmod(ticks, unit)
    return "{:02d}:{:02d}:{:02d}{}{:0{}d}".format(s // 3600, s // 60 % 60, s % 60, separator, fraction, digits)


def to_srt(cues):
    return "\n".join("{}\n{} --> {}\n{}\n".format(i, _clock(c.start, ",", 3), _clock(c.end, ",", 3), c.text)
                     for i, c in enumerate(cues, 1))


def ass_style(width, height, size):
    """Return (font px, side margin px, characters per line) so portrait video also fits."""
    font = max(12, round(min(height, width) * {"small": 0.045, "medium": 0.055, "large": 0.07}[size]))
    margin = round(width * 0.04)
    return font, margin, max(16, min(LINE_CHARS, int((width - 2 * margin) / (font * 0.5))))


def to_ass(cues, width, height, size, hdr):
    font, margin, _ = ass_style(width, height, size)
    # In PQ/HLG full white means peak brightness; use HDR reference white (~58 % signal) instead.
    colour = "&H00949494" if hdr else "&H00FFFFFF"
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\nWrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\nYCbCr Matrix: None\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Inter SemiBold,{f},{c},{c},&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,{o:.1f},{s:.1f},2,"
        "{m},{m},{v},1\n\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    ).format(w=width, h=height, f=font, c=colour, o=font * 0.06, s=font * 0.02, m=margin, v=round(height * 0.05))
    lines = []
    for cue in cues:
        text = cue.text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", "\\N")
        lines.append("Dialogue: 0,{},{},Default,,0,0,0,,{}\n".format(
            _clock(cue.start, ".", 2)[1:], _clock(cue.end, ".", 2)[1:], text))
    return header + "".join(lines)
