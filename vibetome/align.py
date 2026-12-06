"""Word timings for engines that don't report them (Qwen3-TTS), by forced alignment.

Uses torchaudio's MMS_FA bundle (a wav2vec2 CTC model over romanized letters). The text is
known exactly, so alignment only has to place each word in time, which is robust and fast:
a few seconds per chapter on a GPU.

    Aligner(device).words(audio, sample_rate, text) -> [(start, end, t0, t1), ...]

start/end are character offsets of each word in `text`, t0/t1 seconds within `audio`. Words
with nothing alignable (symbols) and words the model can't place get times interpolated from
their neighbours, so every word in the text is returned, in order.
"""
import re
import unicodedata

WORD_RE = re.compile(r'\S+')


def spoken_letters(word):
    """The letters a word is pronounced with, in the aligner's alphabet (a-z and ').
    Numbers are spelled out: '1901' -> 'one thousand nine hundred and one'."""
    out = []
    for piece in re.findall(r"\d+(?:[.,]\d+)*|[^\d]+", word):
        if piece[0].isdigit():
            try:
                from num2words import num2words
                piece = num2words(float(piece.replace(',', '')) if '.' in piece else int(piece.replace(',', '')))
            except Exception:
                continue
        piece = piece.replace('’', "'").replace('‘', "'")
        piece = unicodedata.normalize('NFKD', piece).encode('ascii', 'ignore').decode().lower()
        out.append(re.sub(r"[^a-z']", '', piece))
    return ''.join(out).strip("'")


def tokenize(text):
    """[(start, end, letters)] for each whitespace-separated word of text. start/end are trimmed
    to the word's letters and digits ('“Why' -> 'Why', '“Z”-shaped' -> 'Z”-shaped'), so a
    read-along highlight doesn't include the surrounding quotes and punctuation."""
    out = []
    for m in WORD_RE.finditer(text):
        s, e = m.start(), m.end()
        if any(ch.isalnum() for ch in text[s:e]):
            while not text[s].isalnum():
                s += 1
            while not text[e - 1].isalnum():
                e -= 1
        out.append((s, e, spoken_letters(m.group())))
    return out


def fill_gaps(words, times, duration):
    """times[i] is (t0, t1) or None. Interpolate the Nones between known neighbours, sharing
    the gap by character length. Returns [(start, end, t0, t1)] for every word."""
    n = len(words)
    out = [None] * n
    i = 0
    while i < n:
        if times[i] is not None:
            out[i] = (words[i][0], words[i][1], *times[i])
            i += 1
            continue
        j = i
        while j < n and times[j] is None:
            j += 1
        lo = times[i - 1][1] if i > 0 and times[i - 1] is not None else (out[i - 1][3] if i > 0 else 0.0)
        hi = times[j][0] if j < n else duration
        hi = max(hi, lo)
        lengths = [max(1, words[k][1] - words[k][0]) for k in range(i, j)]
        total, t = sum(lengths), lo
        for k, length in zip(range(i, j), lengths):
            dt = (hi - lo) * length / total
            out[k] = (words[k][0], words[k][1], round(t, 3), round(t + dt, 3))
            t += dt
        i = j
    return out


class Aligner:
    def __init__(self, device=None):
        import torch
        import torchaudio
        self.torch, self.torchaudio = torch, torchaudio
        self.bundle = torchaudio.pipelines.MMS_FA
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.bundle.get_model(with_star=False).to(self.device).eval()
        self.dictionary = self.bundle.get_dict(star=None)
        self.sample_rate = self.bundle.sample_rate

    def words(self, audio, sample_rate, text):
        torch, F = self.torch, self.torchaudio.functional
        words = tokenize(text)
        duration = len(audio) / sample_rate
        if not words:
            return []
        letters = [[self.dictionary[c] for c in w[2] if c in self.dictionary] for w in words]
        flat = [c for w in letters for c in w]
        if not flat or duration < 0.05:
            return fill_gaps(words, [None] * len(words), duration)
        wave = torch.as_tensor(audio, dtype=torch.float32).unsqueeze(0)
        if sample_rate != self.sample_rate:
            wave = F.resample(wave, sample_rate, self.sample_rate)
        with torch.inference_mode():
            emission, _ = self.model(wave.to(self.device))
        frames = emission.size(1)
        if frames < len(flat):  # too short to fit every letter: give up on this unit
            return fill_gaps(words, [None] * len(words), duration)
        targets = torch.tensor([flat], dtype=torch.int32, device=self.device)
        try:
            ali, scores = F.forced_align(emission, targets, blank=0)
        except RuntimeError:
            return fill_gaps(words, [None] * len(words), duration)
        spans = F.merge_tokens(ali[0], scores[0].exp())
        sec_per_frame = wave.size(1) / frames / self.sample_rate
        times, pos = [], 0
        for w in letters:
            if not w:
                times.append(None)
                continue
            group = spans[pos:pos + len(w)]
            pos += len(w)
            times.append((round(group[0].start * sec_per_frame, 3), round(group[-1].end * sec_per_frame, 3)))
        return fill_gaps(words, times, duration)
