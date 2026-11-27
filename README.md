# Russian Subtitle Reader — low-resource ARM build

Reads Russian subtitles off the screen and writes them, line by line, into a
transcript window. Every word it reads goes into a personal dictionary where
you mark words as known.

Built and tuned on a Raspberry Pi 5 (4× Cortex-A76, no GPU) with the video
playing on the same machine.

## What it does

- Watches the bottom of the video monitor (165 px by default, adjustable) and
  finds and reads subtitle text by itself — no region to draw.
- One transcript entry per subtitle, rows kept as on screen; rolling captions
  update in place.
- Ignores text that stays put for more than 8 seconds (logos, watermarks,
  channel names).
- Personal Dictionary panel: every word grouped under its dictionary form,
  with all of its forms, how often each was seen, and a known / unknown mark.
  Stored in SQLite and kept between sessions.

## Requirements

- Linux on a **wlroots Wayland desktop** (labwc, sway, Wayfire…) — screen
  capture uses `grim`, the monitor layout comes from `wlr-randr`.
- XWayland (the window runs through it so it can place itself).
- Two monitors recommended: video on the left, transcript opens on the other.
- Python 3.11+ and system PyQt5.

```
sudo apt install grim wlr-randr python3-pyqt5 python3-venv
```

## Setup

```
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
bash run.sh
```

The OCR models (PaddleOCR PP-OCRv5 text detection and the East-Slavic
recogniser, MNN format) download into `models/` on first run.

## Use

- **Show area** tints the area being read green, and text being ignored red.
  The box beside it sets the height of the area; the bottom edge stays put.
- **Personal Dictionary** opens on launch. Click the dash / check beside a
  word to mark it known or unknown; click the word to see all its forms and
  how often each has appeared. **Knowns** / **Unknowns** filter the list.

The video monitor is the leftmost one; set `SUBS_OUTPUT=<output name>` to
choose another.

## Where things are kept

- Dictionary: `~/.local/share/russian-subtitles/dictionary.sqlite` — the only
  thing kept between sessions: every word, its counts, and known / unknown.
- Log of the current session: `~/.local/state/russian-subtitles/session.log`,
  wiped at every launch.

## How it reads

- Engine: RapidOCR with PaddleOCR PP-OCRv5 mobile models on MNN, FP16 —
  about twice as fast as onnxruntime on the Pi 5's CPU.
- Each word is put in one alphabet: Russian if it is (or can be read as) a
  Russian word, English if it contains letters Russian does not have and is
  not a Russian word (`Explorer`, `Telegram`), otherwise Russian.
- A read counts as the same subtitle when it differs only in Latin/Cyrillic
  look-alike letters, or by a letter or two within half a second when the
  OCR is unsure.

## Credits

OCR models: PaddleOCR (Apache 2.0), packaged by RapidOCR. Morphology:
pymorphy3 with OpenCorpora dictionaries. Inference: MNN (Apache 2.0).
English word list for the alphabet rule: `/usr/share/dict/words` if present.
