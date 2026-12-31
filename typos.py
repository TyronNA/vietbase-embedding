"""Turn clean Vietnamese into the way people type it.

    python typos.py "Đề nghị các phòng ban gửi báo cáo trước ngày 20."

    from typos import Typos
    text, applied = Typos(seed=0)("Đề nghị các phòng ban gửi báo cáo.")
"""
import random
import re
import sys
import unicodedata
from pathlib import Path

TONE = {"\u0301": "s", "\u0300": "f", "\u0309": "r", "\u0303": "x", "\u0323": "j"}
SHAPE = {"\u0302": lambda c: c + c, "\u0306": lambda c: c + "w", "\u031b": lambda c: c + "w"}
WORD = re.compile(r"\w+")
ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
NEAR = {c: "".join(r[j] for j in (i - 1, i + 1) if 0 <= j < len(r)) for r in ROWS for i, c in enumerate(r)}


def strip(s):
    """việc -> viec"""
    s = s.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)))


def telex(word):
    """việc -> vieecj, the raw keys when the input method is off."""
    out, tone = [], ""
    for ch in unicodedata.normalize("NFD", word):
        if ch in TONE:
            tone = TONE[ch]
        elif ch in SHAPE and out:
            out[-1] = SHAPE[ch](out[-1])
        elif ch in "đĐ":
            out.append("dd" if ch == "đ" else "DD")
        else:
            out.append(ch)
    return "".join(out) + tone


def load_abbreviations(path=Path(__file__).parent / "data/abbreviations.tsv"):
    table = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        full, short = line.split("\t")
        table.setdefault(unicodedata.normalize("NFC", full).lower(), []).append(short)
    return table


class Typos:
    KINDS = ("abbreviate", "casual", "strip", "partial", "telex", "slip")

    def __init__(self, seed=0, p_abbreviate=0.6, p_partial=0.5, p_telex=0.15, p_slip=0.15):
        self.rng = random.Random(seed)
        self.p_abbreviate, self.p_partial, self.p_telex, self.p_slip = p_abbreviate, p_partial, p_telex, p_slip
        self.table = load_abbreviations()
        # Longest first, so "anh chị" wins over "anh"
        phrases = sorted(self.table, key=len, reverse=True)
        self.phrases = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, phrases)) + r")(?!\w)", re.IGNORECASE)

    def _words(self, s, p, f):
        return WORD.sub(lambda m: f(m[0]) if self.rng.random() < p else m[0], s)

    def abbreviate(self, s):
        def sub(m):
            # IGNORECASE also matches letters like "ı" that lower() does not map back, hence .get
            short = self.table.get(m[0].lower())
            return self.rng.choice(short) if short and self.rng.random() < self.p_abbreviate else m[0]
        return self.phrases.sub(sub, s)

    def casual(self, s):
        return re.sub(r"[.!?;:]+$", "", s.strip()).lower()

    def strip(self, s):
        return strip(s)

    def partial(self, s):
        return self._words(s, self.p_partial, strip)

    def telex(self, s):
        return self._words(s, self.p_telex, telex)

    def slip(self, s):
        return self._words(s, self.p_slip, self._slip)

    def _slip(self, w):
        """One keyboard slip: swapped, doubled, dropped or neighbouring key."""
        if self.rng.random() < 0.5:
            w = telex(w)
        if len(w) < 3:
            return w
        i, k = self.rng.randrange(1, len(w) - 1), self.rng.random()
        if k < 0.3:
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]
        if k < 0.5:
            return w[:i] + w[i] + w[i:]
        if k < 0.7:
            return w[:i] + w[i + 1:]
        c = w[i].lower()
        return w[:i] + (self.rng.choice(NEAR[c]) if c in NEAR else w[i]) + w[i + 1:]

    def __call__(self, s, kinds=None):
        """Apply `kinds` in order, or 1 to 4 random ones."""
        s = unicodedata.normalize("NFC", s)
        if kinds is None:
            pick = set(self.rng.sample(["abbreviate", "casual", "marks", "slip"], self.rng.randint(1, 4)))
            kinds = [k for k in ("abbreviate", "casual") if k in pick]
            if "marks" in pick:
                kinds += self.rng.choices(["strip", "partial", "telex"], [0.4, 0.4, 0.2])
            if "slip" in pick:
                kinds.append("slip")
        for k in kinds:
            s = getattr(self, k)(s)
        return s, list(kinds)


if __name__ == "__main__":
    t = Typos()
    for text in sys.argv[1:]:
        for kind in Typos.KINDS:
            print(f"{kind:12}{t(text, [kind])[0]}")
