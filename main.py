"""Russian subtitle transcriber — low-resource ARM build.

OCRs the bottom third of the video monitor continuously and writes each new
subtitle line to a transcript window.
"""

from __future__ import annotations

import numpy  # noqa: F401  native libs before Qt
import cv2
import onnxruntime  # noqa: F401

import bisect
import re
import sqlite3
from collections import Counter
import json
import os
import subprocess
import sys
import time

import numpy as np
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QTextBlockFormat, QTextCursor
from PyQt5.QtWidgets import (QApplication, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                             QSpinBox, QTextEdit, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

cv2.setNumThreads(1)

import logging  # noqa: E402

LOG_DIR = os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"),
                       "russian-subtitles")
os.makedirs(LOG_DIR, exist_ok=True)
# One session only: the log starts empty at every launch. What persists
# between sessions is the dictionary (words, counts, known / unknown).
logging.basicConfig(filename=os.path.join(LOG_DIR, "session.log"), filemode="w",
                    level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("subs")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "ocr")

BAND_H = 165              # px, measured up from the bottom of the video monitor
MIN_SCORE = 0.5
TINT = (170, 255, 190, 22)  # very pale green over the area being read
IGNORED_TINT = (255, 60, 60, 70)  # red over text being ignored as static

# Latin letters the recognizer confuses with Cyrillic ones.
LOOKALIKE = str.maketrans({
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
    "k": "к", "m": "м", "t": "т", "h": "н", "b": "в", "n": "п", "u": "и", "r": "г",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
})
_LATIN_LOOKALIKES = set("acepxykmthbnurABCEHKMOPTXY")


def _is_cyr(c: str) -> bool:
    return "\u0400" <= c <= "\u04ff"


_LONE = {"B": "В", "C": "С", "K": "К", "O": "О", "Y": "У", "A": "А",
         "b": "в", "c": "с", "k": "к", "o": "о", "y": "у", "a": "а"}


# ---- which alphabet is each word? -------------------------------------------
#
# Every letter the OCR can emit falls into one of three groups:
#   certainly not Russian  -- Latin letters with no Cyrillic look-alike, and
#                             Ukrainian/Belarusian letters (і ї є ў ґ)
#   certainly not English  -- Cyrillic letters with no Latin look-alike
#   look-alike             -- could be either (a/а, p/р, n/п, r/г, 6/б ...)
# A word with only certainly-not-Russian evidence is English; with only
# certainly-not-English evidence it is Russian; with both, it is a
# misread Russian; with only look-alikes, Russian if it is a Russian word,
# else English if it is an English word, else Russian.

# Latin (and digit) -> Cyrillic readings; several where the OCR confuses more than one.
TO_CYR = {
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у", "k": "к",
    "m": "м", "t": "т", "h": "н", "b": "в", "n": "пн", "u": "иц", "r": "гр", "g": "д",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М", "O": "О",
    "P": "Р", "T": "Т", "X": "Х", "Y": "У", "N": "Н", "6": "б",
}
# Best-effort Cyrillic for certainly-not-Russian letters, used only when such a
# word is outvoted by Cyrillic evidence (pevчanskiй -> певчанский).
LATIN_TO_CYR_FORCED = {"s": "с", "v": "в", "i": "и", "l": "л", "d": "д", "f": "ф",
                       "z": "з", "w": "ш", "j": "й", "q": "к",
                       "і": "и", "ї": "и", "є": "е", "ў": "у", "ґ": "г",
                       "S": "С", "V": "В", "I": "И", "L": "Л", "D": "Д", "F": "Ф",
                       "Z": "З", "W": "Ш", "J": "Й", "Q": "К", "R": "Р", "U": "И", "G": "Д"}
# Cyrillic -> Latin readings, for a word that turns out English
# (Ехрlогег -> Explorer); several where the OCR confuses more than one.
TO_LAT = {
    "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "у": "y", "к": "k",
    "м": "m", "т": "tm", "н": "hn", "в": "b", "п": "n", "и": "u", "г": "r", "д": "g",
    "і": "il", "ї": "i", "є": "e", "ў": "y", "ґ": "g",
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "К": "K", "М": "M", "О": "O",
    "Р": "P", "Т": "T", "Х": "X", "У": "Y", "І": "I", "Ї": "I", "Є": "E",
}
ENGLISH_WORDS = "/usr/share/dict/words"
_ENGLISH: set | None = None


def _english_word(w: str) -> bool:
    global _ENGLISH
    if _ENGLISH is None:
        try:
            with open(ENGLISH_WORDS, encoding="utf-8", errors="ignore") as f:
                _ENGLISH = {ln.strip().lower() for ln in f}
        except OSError:
            _ENGLISH = set()
    return w.lower() in _ENGLISH


def to_latin(w: str) -> str:
    """Latin spelling of an English word; where a Cyrillic letter could be
    more than one Latin letter, keep the spelling that is an English word."""
    options = [""]
    for c in w:
        options = [o + a for o in options for a in TO_LAT.get(c, c)]
        if len(options) > 32:
            options = options[:32]
    return next((o for o in options if _english_word(o)), options[0])


NOT_RUSSIAN = set("dfgijlqsvwzDFGIJLQRSUVWZіїєўґІЇЄЎҐ") - set("g")   # g is read for д
NOT_ENGLISH = set("бжзйлфцчшщъыьэюяёБДЖЗЙЛПФЦЧШЩЪЫЬЭЮЯЁГИ")
_MORPH = None


def _real_word(w: str) -> bool:
    global _MORPH
    if _MORPH is None:
        import pymorphy3
        _MORPH = pymorphy3.MorphAnalyzer()
    return _MORPH.word_is_known(w.lower())


def _russian_readings(w: str, forced: bool = False) -> list[str]:
    """Every Cyrillic spelling of w (ambiguous letters branch). Empty if a
    letter has no Cyrillic reading, unless forced."""
    options = [""]
    for c in w:
        if _is_cyr(c) and c not in "іїєўґІЇЄЎҐ":
            alts = c
        elif c in TO_CYR:
            alts = TO_CYR[c]
        elif forced and c in LATIN_TO_CYR_FORCED:
            alts = LATIN_TO_CYR_FORCED[c]
        elif c.isdigit():
            alts = c
        else:
            return []
        options = [o + a for o in options for a in alts]
        if len(options) > 32:
            options = options[:32]
    return options


def _pick(options: list[str]) -> str:
    return next((o for o in options if _real_word(o)), options[0])


def fix_word(w: str) -> str:
    """Decide one word's alphabet and write it wholly in that alphabet."""
    if not any(c.isalpha() for c in w):
        return w
    not_ru = sum(c in NOT_RUSSIAN for c in w)
    not_en = sum(c in NOT_ENGLISH for c in w)
    if not_ru and not not_en:
        ru = _russian_readings(w)                   # e.g. Net -> Нет
        if ru and any(_real_word(o) for o in ru):
            return _pick(ru)
        return to_latin(w)                          # English: Explorer
    if not_ru and not_en:
        # Both kinds of evidence: a Russian word misread on a hard background
        # (pevчanskiй, футбоlка) -- every such word seen so far was Russian.
        return _pick(_russian_readings(w, forced=True))
    ru = _russian_readings(w, forced=True)
    if not ru:
        return w
    if not not_en and not any(_real_word(o) for o in ru):
        # Only look-alikes and no Russian word: an English word stays English
        # (Armory, OK); anything else leans Russian ([cmex] -> [смех]).
        en = to_latin(w)
        if _english_word(en):
            return en
    return _pick(ru)


def fix_token(tok: str, cyr_line: bool = False) -> str:
    """Apply the per-word alphabet decision to every word in a token
    (a token can hold several: 'Аргеntина.Да')."""
    return re.sub(r"[^\W_]+", lambda mt: fix_word(mt.group(0)), tok)


_PUNCT_SPACE = re.compile(r"(?<=[А-Яа-яЁё»\"')])([,.!?:;…])(?=[А-Яа-яЁё«])")


_BLEEP = re.compile(r"\[[\s_—–\-.1lI|]{1,5}\]?")
_SPEAKER = re.compile(r"(?<!\S)>{1,3}(?=\s|\S)")


def clean(text: str) -> str:
    """Fix OCR look-alikes and make markup consistent: YouTube's censor tag
    always [__], the speaker marker always >>."""
    text = _BLEEP.sub(" [__] ", text)
    text = _SPEAKER.sub(">> ", text)
    toks = text.split()
    cyr_line = sum(any(_is_cyr(c) for c in t) for t in toks) >= 2
    toks = [_LONE.get(t, t) if cyr_line else t for t in toks]
    text = " ".join(fix_token(t, cyr_line) for t in toks)
    return _PUNCT_SPACE.sub(r"\1 ", text)


_PLAYER_TIME = re.compile(r"\d{1,2}:\d{2}\s*/\s*\d{1,2}:\d{2}")


def is_player_ui(row: str) -> bool:
    """YouTube's control bar (time 12:34 / 1:23:45, chapter title, cc) and
    seek-bar specks like '+' or 'I' — never subtitle text."""
    return bool(_PLAYER_TIME.search(row)) or not any(c.isalpha() for c in row) \
        or row.strip() in {"I", "II", "l", "cc", "CC"}


def continues(prev_key: str, key: str) -> bool:
    """The new read is the previous subtitle still being typed out or re-read
    with a different tail: it starts with most of the previous one."""
    if len(prev_key) < 8:
        return False
    if prev_key in key:
        return True                     # a row of the same subtitle appeared
    n = 0
    for a, b in zip(prev_key, key):
        if a != b:
            break
        n += 1
    return n >= 0.6 * len(prev_key)


# Latin letters folded to their Cyrillic look-alike, for comparing reads only.
_TWIN = str.maketrans({"a": "а", "b": "в", "c": "с", "e": "е", "h": "н", "i": "и", "k": "к",
                       "m": "м", "n": "н", "o": "о", "p": "р", "r": "г", "s": "с", "t": "т",
                       "u": "и", "v": "в", "x": "х", "y": "у", "g": "д", "l": "і"})


def fold_twins(key: str) -> str:
    """Two reads that differ only in whether the OCR chose the Latin or the
    Cyrillic version of a look-alike letter fold to the same string."""
    return key.translate(_TWIN)


JITTER_WINDOW_S = 0.5    # a near-identical read this soon after is the same subtitle...
JITTER_CONF = 0.9        # ...if either read is this unsure


def _edits(a: str, b: str, cap: int) -> int:
    """Edit distance between a and b, giving up past cap."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def same_subtitle(key: str, last_key: str, since_s: float, conf: float) -> bool:
    """Is this read the subtitle already written, not a new one?
      * identical, or a row of it went missing
      * identical once Latin look-alikes are folded to Cyrillic (rule A)
      * read within JITTER_WINDOW_S of the last read, one of the two reads
        is low-confidence, and at most 2 letters (or 5%) differ (rule C)"""
    if key == last_key or (len(key) >= 8 and key in last_key):
        return True
    fk, fl = fold_twins(key), fold_twins(last_key)
    if fk == fl:
        return True
    if last_key and since_s <= JITTER_WINDOW_S and conf < JITTER_CONF:
        cap = max(2, int(0.05 * len(last_key)))
        return _edits(fk, fl, cap) <= cap
    return False


def line_key(text: str) -> str:
    """What makes two reads the same line: letters and digits only."""
    return "".join(c for c in text.lower() if c.isalnum())


def monitors() -> list[tuple[str, int, int, int, int]]:
    """Enabled monitors as (name, x, y, w, h) in layout coordinates."""
    outs = json.loads(subprocess.run(["wlr-randr", "--json"], capture_output=True,
                                     text=True, check=True).stdout)
    found = []
    for o in outs:
        if not o.get("enabled"):
            continue
        mode = next((m for m in o["modes"] if m.get("current")), None)
        if mode is not None:
            found.append((o["name"], o["position"]["x"], o["position"]["y"],
                          mode["width"], mode["height"]))
    if not found:
        raise RuntimeError("no enabled monitor found")
    return found


def video_output() -> tuple[int, int, int, int]:
    """The leftmost enabled monitor: (x, y, w, h). Override with SUBS_OUTPUT=<name>."""
    mons = monitors()
    want = os.environ.get("SUBS_OUTPUT")
    pick = next((m for m in mons if m[0] == want), None) if want else None
    pick = pick or min(mons, key=lambda m: m[1])
    return pick[1:]


def reader_output(video: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    """Where the transcript window goes: the largest monitor that is not the
    video one. None if there is only one monitor."""
    others = [m[1:] for m in monitors() if m[1:] != tuple(video)]
    return max(others, key=lambda g: g[2] * g[3]) if others else None


def grab(x, y, w, h) -> np.ndarray:
    data = subprocess.run(["grim", "-g", f"{x},{y} {w}x{h}", "-t", "ppm", "-"],
                          capture_output=True, check=True).stdout
    # P6\n<w> <h>\n255\n<pixels>
    head_end = 0
    for _ in range(3):
        head_end = data.index(b"\n", head_end) + 1
    pw, ph = (int(v) for v in data[3:head_end].split()[:2])
    rgb = np.frombuffer(data, np.uint8, pw * ph * 3, head_end).reshape(ph, pw, 3)
    return rgb[:, :, ::-1]


def has_cyrillic(s: str) -> bool:
    return any("Ѐ" <= c <= "ӿ" for c in s)


WORD_RE = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*")
DATA_DIR = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
                        "russian-subtitles")


class Dictionary:
    """Every word ever transcribed, grouped into families by dictionary form
    (pymorphy3), all on disk in SQLite.

      words     word -> family, times seen
      families  family -> known, number of forms, tally of all encounters
      forms     every real form of each family, calculated once and kept

    Known / unknown belongs to the family: one known form makes every form
    known, including forms not seen yet."""

    def __init__(self):
        import pymorphy3
        self.morph = pymorphy3.MorphAnalyzer()
        os.makedirs(DATA_DIR, exist_ok=True)
        db = self.db = sqlite3.connect(os.path.join(DATA_DIR, "dictionary.sqlite"))
        db.execute("CREATE TABLE IF NOT EXISTS words ("
                   " word TEXT PRIMARY KEY, known INTEGER NOT NULL DEFAULT 0)")
        wcols = [r[1] for r in db.execute("PRAGMA table_info(words)")]
        if "lemma" not in wcols:
            db.execute("ALTER TABLE words ADD COLUMN lemma TEXT")
        if "count" not in wcols:
            db.execute("ALTER TABLE words ADD COLUMN count INTEGER NOT NULL DEFAULT 1")
        db.execute("CREATE TABLE IF NOT EXISTS families ("
                   " lemma TEXT PRIMARY KEY, known INTEGER NOT NULL DEFAULT 0)")
        fcols = [r[1] for r in db.execute("PRAGMA table_info(families)")]
        if "nforms" not in fcols:
            db.execute("ALTER TABLE families ADD COLUMN nforms INTEGER")
        if "tally" not in fcols:
            db.execute("ALTER TABLE families ADD COLUMN tally INTEGER NOT NULL DEFAULT 0")
        db.execute("CREATE TABLE IF NOT EXISTS forms ("
                   " lemma TEXT NOT NULL, form TEXT NOT NULL, PRIMARY KEY(lemma, form))")
        db.execute("CREATE INDEX IF NOT EXISTS words_lemma ON words(lemma)")

        # One-time conversions of older saves.
        for word, known in db.execute(
                "SELECT word, known FROM words WHERE lemma IS NULL").fetchall():
            lem = self.lemma(word)
            db.execute("UPDATE words SET lemma = ? WHERE word = ?", (lem, word))
            db.execute("INSERT OR IGNORE INTO families(lemma) VALUES(?)", (lem,))
            if known:
                db.execute("UPDATE families SET known = 1 WHERE lemma = ?", (lem,))
        for (lem,) in db.execute(
                "SELECT lemma FROM families WHERE nforms IS NULL").fetchall():
            self._store_forms(lem)
            db.execute("UPDATE families SET tally ="
                       " (SELECT COALESCE(SUM(count), 0) FROM words WHERE lemma = ?)"
                       " WHERE lemma = ?", (lem, lem))
        db.commit()

    # -- reads ---------------------------------------------------------------
    def families(self):
        """(lemma, known, nforms, tally), alphabetical."""
        return db_rows(self.db, "SELECT lemma, known, nforms, tally FROM families"
                                " ORDER BY lemma")

    def family(self, lemma: str):
        return self.db.execute("SELECT known, nforms, tally FROM families WHERE lemma = ?",
                               (lemma,)).fetchone()

    def forms(self, lemma: str) -> list[tuple[str, int]]:
        """Every form with its count: dictionary form first, then A-Z."""
        rows = self.db.execute(
            "SELECT f.form, COALESCE(w.count, 0) FROM forms f"
            " LEFT JOIN words w ON w.word = f.form AND w.lemma = f.lemma"
            " WHERE f.lemma = ? ORDER BY f.form", (lemma,)).fetchall()
        return sorted(rows, key=lambda r: (r[0] != lemma, r[0]))

    # -- writes --------------------------------------------------------------
    def lemma(self, word: str) -> str:
        p = self.morph.parse(word)
        return p[0].normal_form if p else word

    def _store_forms(self, lemma: str, seen: str | None = None):
        """Calculate every real form of the family once and keep it."""
        forms = {lemma}
        forms.update(r[0] for r in self.db.execute(
            "SELECT word FROM words WHERE lemma = ?", (lemma,)))
        if seen:
            forms.add(seen)
        probe = seen or next(iter(forms - {lemma}), lemma)
        for p in self.morph.parse(probe):
            if p.normal_form == lemma:
                forms.update(f.word for f in p.lexeme)
                break
        self.db.executemany("INSERT OR IGNORE INTO forms(lemma, form) VALUES(?, ?)",
                            [(lemma, f) for f in forms])
        self.db.execute("UPDATE families SET nforms ="
                        " (SELECT COUNT(*) FROM forms WHERE lemma = ?) WHERE lemma = ?",
                        (lemma, lemma))

    def add_from(self, text: str, replaced: str = "") -> list[tuple[str, str, bool]]:
        """Count every word of a transcribed line. When a rolling caption grew
        and replaced `replaced`, only the words it added are counted.
        Returns (lemma, word, family_is_new) for each word counted."""
        words = Counter(w.lower() for w in WORD_RE.findall(text))
        words -= Counter(w.lower() for w in WORD_RE.findall(replaced))
        changes = []
        for w, n in words.items():
            row = self.db.execute("SELECT lemma FROM words WHERE word = ?", (w,)).fetchone()
            new_family = False
            if row:
                lem = row[0]
                self.db.execute("UPDATE words SET count = count + ? WHERE word = ?", (n, w))
            else:
                lem = self.lemma(w)
                self.db.execute("INSERT INTO words(word, known, lemma, count)"
                                " VALUES(?, 0, ?, ?)", (w, lem, n))
                cur = self.db.execute("INSERT OR IGNORE INTO families(lemma) VALUES(?)", (lem,))
                new_family = cur.rowcount == 1
                if new_family:
                    self._store_forms(lem, w)
                elif not self.db.execute("SELECT 1 FROM forms WHERE lemma = ? AND form = ?",
                                         (lem, w)).fetchone():
                    self._store_forms(lem, w)        # a form the table lacked
            self.db.execute("UPDATE families SET tally = tally + ? WHERE lemma = ?", (n, lem))
            changes.append((lem, w, new_family))
        if changes:
            self.db.commit()
        return changes

    def toggle(self, lemma: str) -> int:
        self.db.execute("UPDATE families SET known = 1 - known WHERE lemma = ?", (lemma,))
        self.db.commit()
        return self.family(lemma)[0]


def db_rows(db, sql, args=()):
    return db.execute(sql, args).fetchall()


STATIC_S = 8.0          # text at one spot longer than this is not a subtitle
STATIC_PX = 10          # how far a box may shift and still be the same spot


STATIC_SIMILAR = 0.2    # letters that may differ between readings of the same logo
LOCK_INSIDE = 0.7       # share of a box inside a locked region for it to be dropped
LOCK_RELEASE_S = 5.0    # a locked region empty this long is released
TRACK_GRACE_S = 1.0     # a candidate missing from a read keeps its timer this long


class StaticText:
    """Logos, watermarks, channel names: text that stays at the same place
    far longer than any subtitle.

    Candidates: a box at the same spot whose text reads the same or nearly
    the same (a changing background garbles a letter or two) keeps one timer.
    Past STATIC_S the spot is LOCKED: from then on every box lying mostly
    inside it is dropped however it reads, until the spot has been empty for
    LOCK_RELEASE_S -- unless a box there reads confidently as clearly
    different text, which means a real subtitle has taken the spot."""

    def __init__(self):
        self.tracks: list[list] = []    # [x0, y0, x1, y1, folded key, first seen, last seen]
        self.locks: list[list] = []     # [x0, y0, x1, y1, last occupied, folded key]

    @staticmethod
    def _inside(r, lock) -> float:
        iw = min(r[2], lock[2]) - max(r[0], lock[0])
        ih = min(r[3], lock[3]) - max(r[1], lock[1])
        area = max(1.0, (r[2] - r[0]) * (r[3] - r[1]))
        return max(0.0, iw) * max(0.0, ih) / area

    def filter(self, found, t: float):
        keep, used = [], set()
        for item in found:
            b, tx, _sc = item
            r = (float(b[:, 0].min()), float(b[:, 1].min()),
                 float(b[:, 0].max()), float(b[:, 1].max()))
            fk = fold_twins(line_key(clean(tx)))
            lock = next((lk for lk in self.locks if self._inside(r, lk) >= LOCK_INSIDE), None)
            if lock is not None:
                cap = len(lock[5]) // 2
                if item[2] >= 0.9 and fk and _edits(fk, lock[5], cap) > cap:
                    # Confidently different text where the logo was: a real
                    # subtitle has taken the spot. Release it, read normally.
                    self.locks.remove(lock)
                else:
                    lock[4] = t
                    continue
            match = None
            for i, tr in enumerate(self.tracks):
                if i in used or max(abs(tr[j] - r[j]) for j in range(4)) > STATIC_PX:
                    continue
                cap = max(2, int(STATIC_SIMILAR * len(tr[4])))
                if fk and tr[4] and (fk == tr[4] or _edits(fk, tr[4], cap) <= cap):
                    match = i
                    break
            if match is None:
                self.tracks.append([*r, fk, t, t])
                used.add(len(self.tracks) - 1)
                keep.append(item)
                continue
            used.add(match)
            tr = self.tracks[match]
            tr[:4], tr[4], tr[6] = r, fk, t
            if t - tr[5] > STATIC_S:
                p = STATIC_PX
                self.locks.append([r[0] - p, r[1] - p, r[2] + p, r[3] + p, t, fk])
            else:
                keep.append(item)
        self.tracks = [tr for i, tr in enumerate(self.tracks)
                       if i in used or t - tr[6] <= TRACK_GRACE_S]
        self.locks = [lk for lk in self.locks if t - lk[4] <= LOCK_RELEASE_S]
        static = [tuple(int(v) for v in lk[:4]) for lk in self.locks]
        return keep, static


class Reader(QThread):
    line = pyqtSignal(str, bool)        # text, replaces previous line
    status = pyqtSignal(str)
    ignored = pyqtSignal(list)          # band-local rects of text being ignored

    def __init__(self, band: tuple[int, int, int, int]):
        super().__init__()
        self.band = band
        self.running = True

    def _engine(self):
        """PP-OCRv5 detection + Russian (eslav) recognition on MNN, FP16.
        Measured on this Pi with video playing: about 2x faster finding text
        and 1.5x faster reading it than onnxruntime, same accuracy."""
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import EngineType, LangRec, ModelType, OCRVersion
        os.makedirs(MODEL_DIR, exist_ok=True)
        ocr = RapidOCR(params={
            "Global.use_cls": False,
            "Global.log_level": "error",
            "Global.model_root_dir": MODEL_DIR,
            "Det.engine_type": EngineType.MNN,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE,
            "Det.limit_type": "max",
            "Det.limit_side_len": 960,
            "Rec.engine_type": EngineType.MNN,
            "Rec.lang_type": LangRec.ESLAV,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        })
        # RapidOCR opens MNN sessions with defaults; reopen them with two
        # threads and FP16 arithmetic, which this CPU supports natively.
        for stage in (ocr._load_det_model(), ocr._load_rec_model()):
            sess = stage.session
            sess.session = sess.interpreter.createSession(
                {"numThread": 2, "precision": "low", "backend": "CPU"})
            sess.input_tensor = sess.interpreter.getSessionInput(sess.session)
        return ocr

    def run(self):
        self.status.emit("loading…")
        try:
            ocr = self._engine()
        except Exception as exc:                        # noqa: BLE001
            log.exception("startup failed")
            self.status.emit(f"error: {exc}")
            return
        log.info("reading band %s", self.band)
        self.status.emit("reading")
        last_text = last_key = ""
        statics, last_static = StaticText(), []
        last_seen = 0.0          # when the current subtitle was last read
        last_conf = 1.0          # OCR confidence of the read that wrote it
        while self.running:
            try:
                x, y, w, h = self.band         # may be changed from the toolbar
                img = grab(x, y, w, h)
                t = time.monotonic()
                res = ocr(img)
                ms = (time.monotonic() - t) * 1000
                found = []
                if getattr(res, "boxes", None) is not None:
                    found = [(np.asarray(bx, dtype=np.float32), tx.strip(), float(sc))
                             for bx, tx, sc in zip(res.boxes, res.txts, res.scores)]
                found, static = statics.filter(found, t)
                if static != last_static:
                    last_static = static
                    self.ignored.emit(static)
                rows = self._rows(found)
                # One transcript line per row on screen; player UI rows dropped.
                lines = (clean(" ".join(tx for _b, tx in row)) for row in rows)
                text = "\n".join(ln for ln in lines if not is_player_ui(ln))
                log.info("read %.0fms -> %s", ms, [(tx, round(sc, 2)) for _b, tx, sc in found][:8])
                key = line_key(text)
                if not key:
                    continue
                conf = min((sc for _b, tx, sc in found if not is_player_ui(clean(tx))),
                           default=1.0)
                if same_subtitle(key, last_key, t - last_seen, min(conf, last_conf)):
                    last_seen = t
                    continue
                grows = continues(last_key, key)
                last_text, last_key = text, key
                last_seen, last_conf = t, conf
                log.info("LINE%s %s", " (grew)" if grows else "", text.replace("\n", " / "))
                self.line.emit(text, grows)
            except Exception as exc:                    # noqa: BLE001
                log.exception("read failed")
                self.status.emit(f"error: {exc}")
                time.sleep(1.0)

    @staticmethod
    def _rows(found):
        """Subtitle text grouped into rows, top to bottom, left to right.
        Non-Cyrillic pieces (>>, numbers, names) are kept only when they sit
        within the block that holds the Russian text."""
        found = [f for f in found if f[2] >= MIN_SCORE and f[1]]
        cyr = [f for f in found if has_cyrillic(f[1])]
        if not cyr:
            return []
        top = min(float(b[:, 1].min()) for b, _t, _s in cyr)
        bot = max(float(b[:, 1].max()) for b, _t, _s in cyr)
        h = float(np.median([b[:, 1].max() - b[:, 1].min() for b, _t, _s in cyr]))
        keep = [f for f in found
                if has_cyrillic(f[1]) or (float(f[0][:, 1].max()) >= top - h * 0.5
                                          and float(f[0][:, 1].min()) <= bot + h * 0.5)]
        keep.sort(key=lambda f: float(f[0][:, 1].mean()))
        rows: list[list] = []
        for b, t, _s in keep:
            cy = float(b[:, 1].mean())
            if rows and abs(cy - rows[-1][0][0]) < h * 0.5:
                rows[-1][1].append((b, t))
            else:
                rows.append([(cy,), [(b, t)]])
        out = []
        for _c, items in rows:
            items.sort(key=lambda it: float(it[0][:, 0].min()))
            out.append(items)
        return out


class Tint(QWidget):
    """Click-through pale green over the area being read."""

    def __init__(self, band):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setGeometry(*band)
        self.ignored: list = []

    def set_ignored(self, rects: list):
        self.ignored = rects
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(*TINT))
        for x0, y0, x1, y1 in self.ignored:       # text being ignored: red
            p.fillRect(x0 - 3, y0 - 3, x1 - x0 + 6, y1 - y0 + 6, QColor(*IGNORED_TINT))


class DictionaryPanel(QTreeWidget):
    """One row per word family, alphabetical:
         check / dash   dictionary form   forms (tally)
    Click the marker to toggle known / unknown; click the word to show or
    hide every form with its count.

    Built once. After that rows are only added or updated in place; a
    family's form rows exist only while it is expanded."""

    CHECK, DASH = "\u2713", "\u2013"

    def __init__(self, dictionary: Dictionary):
        super().__init__()
        self.d = dictionary
        self.show_known = self.show_unknown = True
        self.items: dict[str, QTreeWidgetItem] = {}
        self.order: list[str] = []          # lemmas in row order
        self._bold = QFont()
        self._bold.setBold(True)
        self.setColumnCount(3)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)
        self.setIndentation(0)
        self.setUniformRowHeights(True)
        self.setExpandsOnDoubleClick(False)
        self.setSelectionMode(QTreeWidget.NoSelection)
        self.setFocusPolicy(Qt.NoFocus)
        hdr = self.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.setColumnWidth(0, 30)
        self.setFixedWidth(300)
        self.setStyleSheet("QTreeWidget{background:#151a20; border:1px solid #2b3440;"
                           " border-radius:6px; font-size:15px;}"
                           "QTreeWidget::item{padding:2px 0;}")
        self.itemClicked.connect(self._clicked)
        self._build()

    # -- rows ----------------------------------------------------------------
    def _make(self, lemma, known, nforms, tally) -> QTreeWidgetItem:
        it = QTreeWidgetItem(["", lemma, ""])
        it.setData(1, Qt.UserRole, lemma)
        it.setFont(0, self._bold)
        it.setTextAlignment(0, Qt.AlignCenter)
        it.setForeground(2, QColor("#6c7787"))
        it.setTextAlignment(2, Qt.AlignRight | Qt.AlignVCenter)
        self._paint(it, known, nforms, tally)
        return it

    def _paint(self, it, known, nforms, tally):
        it.setText(0, self.CHECK if known else self.DASH)
        it.setForeground(0, QColor("#4fd08a" if known else "#f2c46d"))
        it.setText(2, f"{nforms} ({tally})")
        it.setData(0, Qt.UserRole, bool(known))
        it.setHidden(not (self.show_known if known else self.show_unknown))

    def _build(self):
        rows = self.d.families()
        items = []
        for lemma, known, nforms, tally in rows:
            it = self._make(lemma, known, nforms or 0, tally)
            self.items[lemma] = it
            items.append(it)
        self.order = [r[0] for r in rows]
        self.addTopLevelItems(items)
        for it in items:                     # hidden state needs the item in the tree
            it.setHidden(not (self.show_known if it.data(0, Qt.UserRole)
                              else self.show_unknown))

    def _fill(self, it):
        lemma = it.data(1, Qt.UserRole)
        kids = []
        for form, n in self.d.forms(lemma):
            c = QTreeWidgetItem(["", "    " + form, f"Count: {n}"])
            c.setData(2, Qt.UserRole, form)
            dim = "#9aa4b2" if n else "#566070"
            c.setForeground(1, QColor(dim))
            c.setForeground(2, QColor(dim))
            c.setTextAlignment(2, Qt.AlignRight | Qt.AlignVCenter)
            kids.append(c)
        it.addChildren(kids)

    # -- updates -------------------------------------------------------------
    def apply(self, changes):
        """Reflect words just counted: insert new families, update numbers."""
        for lemma in dict.fromkeys(l for l, _w, _n in changes):
            known, nforms, tally = self.d.family(lemma)
            it = self.items.get(lemma)
            if it is None:
                it = self._make(lemma, known, nforms, tally)
                i = bisect.bisect_left(self.order, lemma)
                self.order.insert(i, lemma)
                self.items[lemma] = it
                self.insertTopLevelItem(i, it)
                self._paint(it, known, nforms, tally)
                continue
            self._paint(it, known, nforms, tally)
            if it.isExpanded():
                it.takeChildren()
                self._fill(it)

    def set_filter(self, known: bool, unknown: bool):
        self.show_known, self.show_unknown = known, unknown
        for it in self.items.values():
            it.setHidden(not (known if it.data(0, Qt.UserRole) else unknown))

    def _clicked(self, item, col: int):
        lemma = item.data(1, Qt.UserRole)
        if lemma is None:
            return                              # a form row
        if col == 0:
            known = self.d.toggle(lemma)
            _k, nforms, tally = self.d.family(lemma)
            self._paint(item, known, nforms, tally)
        elif item.isExpanded():
            item.setExpanded(False)
            item.takeChildren()
        else:
            self._fill(item)
            item.setExpanded(True)


class Window(QWidget):
    def __init__(self, tint: Tint, reader, monitor_h: int, dictionary: Dictionary):
        super().__init__()
        self.tint = tint
        self.reader = reader
        self.dictionary = dictionary
        self.setWindowTitle("Russian Subtitles")
        self.resize(720, 900)
        self.setStyleSheet(
            "QWidget{background:#101318; color:#e6ebf2;}"
            "QPushButton{background:#1c222b; border:1px solid #2b3440; border-radius:6px;"
            " padding:5px 12px; font-size:13px;}"
            "QPushButton:checked{background:#2d4a3a; border-color:#3f7a59;}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 8)
        bar = QHBoxLayout()
        self.btn_area = QPushButton("Show area")
        self.btn_area.setCheckable(True)
        self.btn_area.toggled.connect(self._show_area)
        bar.addWidget(self.btn_area)
        self.height_box = QSpinBox()
        self.height_box.setRange(20, monitor_h)
        self.height_box.setValue(reader.band[3])
        self.height_box.setSuffix(" px")
        self.height_box.setToolTip("Height of the area being read; the bottom stays put")
        self.height_box.setStyleSheet("QSpinBox{background:#1c222b; border:1px solid #2b3440;"
                                      " border-radius:6px; padding:4px 6px; font-size:13px;}")
        self.height_box.valueChanged.connect(self._set_height)
        self.height_box.setVisible(False)
        bar.addWidget(self.height_box)
        bar.addStretch(1)
        self.btn_known = QPushButton("Knowns")
        self.btn_unknown = QPushButton("Unknowns")
        for b in (self.btn_known, self.btn_unknown):
            b.setCheckable(True)
            b.setChecked(True)
            b.setVisible(False)
            b.toggled.connect(self._filter)
            bar.addWidget(b)
        self.btn_dict = QPushButton("Personal Dictionary")
        self.btn_dict.setCheckable(True)
        self.btn_dict.toggled.connect(self._show_dict)
        bar.addWidget(self.btn_dict)
        lay.addLayout(bar)
        body = QHBoxLayout()
        self.text = QTextEdit(readOnly=True)
        self.text.setFont(QFont("DejaVu Sans", 20))
        self.text.setStyleSheet("border:none;")
        body.addWidget(self.text, 1)
        self.panel = DictionaryPanel(dictionary)
        self.panel.setVisible(False)
        body.addWidget(self.panel)
        lay.addLayout(body, 1)
        self.state = QLabel("")
        self.state.setStyleSheet("color:#6c7787; font-size:12px;")
        lay.addWidget(self.state)
        self._entry_start: int | None = None
        self._last_line = ""

    def _show_area(self, on: bool):
        self.tint.setVisible(on)
        self.height_box.setVisible(on)

    def _show_dict(self, on: bool):
        self.btn_known.setVisible(on)
        self.btn_unknown.setVisible(on)
        if on:
            self.resize(self.width() + 310, self.height())
        else:
            self.resize(max(400, self.width() - 310), self.height())
        self.panel.setVisible(on)

    def _filter(self, _on=None):
        self.panel.set_filter(self.btn_known.isChecked(), self.btn_unknown.isChecked())

    def _set_height(self, h: int):
        """Bottom edge fixed; the top moves."""
        x, y, w, old_h = self.reader.band
        band = (x, y + old_h - h, w, h)
        self.reader.band = band
        self.tint.setGeometry(*band)
        log.info("band height %d -> %s", h, band)

    def add(self, line: str, replaces: bool):
        """One subtitle = one entry, its rows kept as separate lines. A
        rolling caption that grew replaces the entry before it."""
        bar = self.text.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 4
        doc = self.text.document()
        cur = QTextCursor(doc)
        if replaces and self._entry_start is not None:
            cur.setPosition(self._entry_start)
            cur.movePosition(QTextCursor.End, QTextCursor.KeepAnchor)
            cur.removeSelectedText()
        else:
            cur.movePosition(QTextCursor.End)
            if not doc.isEmpty():
                fmt = QTextBlockFormat()
                fmt.setTopMargin(14)            # gap between subtitles
                cur.insertBlock(fmt)
        self._entry_start = cur.position()
        rows = line.split("\n")
        changes = self.dictionary.add_from(line, self._last_line if replaces else "")
        if changes:
            self.panel.apply(changes)
        self._last_line = line
        cur.insertText(rows[0])
        tight = QTextBlockFormat()
        for row in rows[1:]:
            cur.insertBlock(tight)
            cur.insertText(row)
        if follow:
            bar.setValue(bar.maximum())

    def closeEvent(self, e):
        self.tint.close()
        QApplication.instance().quit()
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    mx, my, mw, mh = video_output()
    band = (mx, my + mh - BAND_H, mw, BAND_H)
    tint = Tint(band)
    reader = Reader(band)
    win = Window(tint, reader, mh, Dictionary())
    reader.line.connect(win.add, Qt.QueuedConnection)
    reader.status.connect(win.state.setText)
    reader.ignored.connect(tint.set_ignored, Qt.QueuedConnection)
    app.aboutToQuit.connect(lambda: (setattr(reader, "running", False), reader.wait(3000)))
    win.show()
    win.btn_dict.setChecked(True)               # dictionary open on launch
    target = reader_output((mx, my, mw, mh))
    if target is not None:                      # open on the other monitor
        ox, oy, ow, oh = target
        win.setGeometry(ox + 30, oy + 30, min(win.width(), ow - 60), min(win.height(), oh - 90))
    reader.start()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
