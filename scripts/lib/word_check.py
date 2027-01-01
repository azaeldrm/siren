#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""ASR word-error-rate checker and deterministic 2,000-word corpus generator for siren.

Modes:
  --self-test                 Run unit tests for alignment, WER, normalization, and corpus stats.
  --write-corpus <path>       Write the built-in deterministic >=2,000-word English prose corpus.
  --transcribe <wav>          Transcribe a mono PCM16 WAV with faster-whisper (base.en, local only).
  --score-batch <spec.json>   Transcribe/score a batch of WAV entries against one text corpus.

WAV decoding uses Python stdlib wave + numpy with linear resampling to 16 kHz float32,
avoiding external audio container decoders. Pure stdlib suffices for --self-test and --write-corpus.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TARGET_SR = 16000
DEFAULT_WHISPER_MODEL = "base.en"
SENTENCE_MISSING_RECALL_THRESHOLD = 0.50
SENTENCE_REPEAT_NGRAM_SIZE = 5

# Deterministic, original English prose corpus across varied topics:
# science, travel, history, everyday life, technology, plus ordinary numbers,
# dates, prices, times, abbreviations, and names. One sentence per line.
CORPUS_SENTENCES: tuple[str, ...] = (
    # Science & nature (20 sentences)
    "Ocean tides follow the gravitational pull of the moon and the sun across two high cycles every day.",
    "During the spring melt, cold runoff from mountain ridges feeds clear rivers that flow into wide valleys.",
    "Scientists measured the ambient temperature at 18 degrees Celsius before sunrise near the weather station.",
    "Honeybees navigate between wildflowers and their hive by tracking polarized sunlight and local landmarks.",
    "A thin layer of frost formed across the botanical garden shortly after the barometer dropped at 5:15 a.m.",
    "Migrating geese fly in sweeping formations that reduce wind resistance for the birds trailing behind them.",
    "Volcanic basalt cools rapidly when lava meets coastal water, creating tall hexagonal columns along the shore.",
    "Astronomers catalogued 42 faint asteroids during the clear observation window on 14 October 2025.",
    "Forest soil stores vast amounts of carbon inside decaying leaves, fungal networks, and deep root systems.",
    "Acoustic researchers recorded harbor seals beneath the ice shelf using battery-powered underwater microphones.",
    "Solar panels convert daylight into direct current, which an inverter transforms for standard household circuits.",
    "Coral reefs shelter roughly one quarter of known marine species despite covering less than one percent of the seabed.",
    "Desert tortoises spend the hottest afternoon hours inside shaded burrows to conserve body moisture.",
    "Dr. Hannah Sato presented her rainfall models to the regional hydrology board on 3 May 2026.",
    "Freshwater mussels filter suspended sediment from slow streams and serve as reliable indicators of water quality.",
    "Atmospheric pressure decreases with altitude, so water boils at a lower temperature on high alpine plateaus.",
    "Botanists pressed rare fern specimens between absorbent sheets inside oak cabinets built over a century ago.",
    "Sound travels more than four times faster through dense ocean water than it does through dry coastal air.",
    "Glaciers grind loose boulders into fine rock flour that turns downstream glacial lakes a pale milky blue.",
    "Lightning heats a narrow channel of air in a fraction of a second, producing the shock wave we hear as thunder.",
    # Travel & geography (20 sentences)
    "The early commuter train departed Platform 4 at 7:40 a.m. and crossed the steel suspension bridge on time.",
    "Passengers traveling from Lisbon to Porto enjoyed smooth coastal views past terraced vineyards and small stations.",
    "A round-trip ferry ticket to the northern island costs $19.50 for adults and $9.75 for students.",
    "After checking our bags at Terminal B, we walked past three quiet bookshops toward the departure gate.",
    "Cyclists followed the paved river path for 12 kilometers before stopping beside a stone footbridge for lunch.",
    "The harbor pilot guided the cargo vessel carefully through the foggy channel toward the outer breakwater.",
    "Our guide, Mr. Thomas Reid, pointed out the old lighthouse that warned ships away from shallow granite reefs.",
    "Small mountain villages often rely on narrow switchback roads that stay closed during heavy winter snowstorms.",
    "Travelers packed waterproof jackets, spare wool socks, and printed trail maps before leaving the timber lodge.",
    "At the border crossing, customs officers inspected the manifests for three refrigerated trucks carrying fresh fruit.",
    "High-speed rail lines connect major inland capitals in under three hours without airport security delays.",
    "The night market opened at 6:00 p.m. along the canal, lit by paper lanterns and warm kitchen windows.",
    "Local buses accept contactless cards, though exact coins of $2.25 are still welcome on the rural express route.",
    "A sturdy cedar boardwalk protects delicate coastal dunes from footsteps during the busy July holiday week.",
    "From the upper observation deck, visitors could trace the winding canyon walls for nearly 25 miles.",
    "Flight attendants reminded everyone to stow small backpacks neatly beneath the seat directly ahead of them.",
    "The wooden tram climbed the steep cobblestone hill slowly, ringing its brass bell at each narrow intersection.",
    "Car rentals near the central station averaged $48.00 per day when booked before 12 June 2025.",
    "We watched fishing trawlers return at dusk while gulls circled patiently above the quiet wooden pier.",
    "A scenic highway hugs the rocky peninsula, offering pullouts where drivers can pause to photograph the bay.",
    # History & culture (20 sentences)
    "Stone masons built the vaulted civic library between 1884 and 1891 using local limestone blocks.",
    "Merchants along ancient caravan routes traded silk bolts, dried spices, copper vessels, and glass beads.",
    "Early printing presses made affordable pamphlets and almanacs available to craftsmen across crowded towns.",
    "Archivists uncovered 16 handwritten harbor ledgers inside a dry cedar chest during the museum renovation.",
    "In 1928, municipal planners planted rows of elm and maple trees along the newly paved boulevard.",
    "Brass sextants allowed sailors to estimate latitude by measuring the angle between the horizon and the noon sun.",
    "The neighborhood choir rehearsed traditional folk ballads every Thursday evening inside the brick chapel.",
    "Potters shaped storage jars on heavy foot-driven wheels before firing them slowly inside brick kilns.",
    "Prof. David Miller gave a public lecture on Roman aqueduct engineering at 4:30 p.m. last Tuesday.",
    "Canal locks lifted flat-bottomed barges up gentle hillsides so timber and coal could reach inland factories.",
    "Museum admission is $12.00 on weekdays, while the courtyard sculpture garden remains free throughout the year.",
    "Newspaper editors once relied on telegraph clerks to receive breaking dispatches from distant port cities.",
    "Weavers dyed coarse linen fabric with indigo leaves, walnut hulls, and crushed berries from nearby fields.",
    "The restored clock tower chimes softly on the quarter hour and marks noon with twelve resonant strokes.",
    "Maps drawn in the seventeenth century decorated unknown oceans with compass roses and ornate sailing ships.",
    "Community theater volunteers painted canvas backdrops and hemmed velvet curtains weeks before opening night.",
    "Iron suspension cables replaced brittle wooden trusses on several busy valley bridges after 1875.",
    "Catalog cards typed in neat purple ink helped researchers locate old parish registers and census books.",
    "Street lamps burned whale oil and later coal gas before electric filaments illuminated the evening sidewalks.",
    "The annual harvest fair draws bakers, woodworkers, and fiddle players from nine surrounding counties.",
    # Everyday life & food (20 sentences)
    "Claire stirred chopped onions, garlic, and diced carrots in olive oil until the kitchen smelled warm and savory.",
    "The corner bakery sells sourdough loaves for $6.50 and warm cinnamon buns every morning after 7:00 a.m.",
    "Before the storm arrived, neighbors secured patio umbrellas, cleared storm drains, and tested spare flashlights.",
    "A quick coat of pale grey paint brightened the narrow hallway and concealed decades of minor scuffs.",
    "Ms. Rachel Gomez scheduled the dental checkup for 10:15 a.m. on 22 September 2026.",
    "Freshly laundered cotton sheets dried quickly on the backyard clothesline under a steady afternoon breeze.",
    "He brewed a small pot of black coffee, sliced two ripe pears, and opened the morning newspaper.",
    "Community gardeners share compost bins, brass hose nozzles, and sturdy wheelbarrows stored inside the shed.",
    "Our hardware receipt totaled $34.80 after buying wood screws, masking tape, and two cedar brackets.",
    "Children built low dams from flat creek stones while their parents watched from a wool blanket nearby.",
    "Soaking dried chickpeas overnight cuts stovetop cooking time nearly in half and improves their tender texture.",
    "The local library stays open until 8:00 p.m. on Wednesdays and offers quiet tables on the second floor.",
    "A sharp paring knife makes peeling apples and trimming green beans faster and far safer than a dull blade.",
    "After walking the dog around the reservoir, Ben hung his muddy boots on the covered porch rack.",
    "Farmers stacked crates of sweet corn, heirloom tomatoes, and crisp radishes beneath striped canvas awnings.",
    "Simple cedar shelves keep winter sweaters folded neatly away from direct sunlight inside the hall closet.",
    "Mrs. Nora Patel baked rosemary focaccia for the block dinner and left extra napkins beside the serving bowl.",
    "Regular oil changes and proper tire pressure keep a family sedan dependable past 150,000 miles.",
    "Replacing worn weather stripping around the front door lowered our monthly heating bill by $27.40.",
    "The afternoon rain tapped steadily against the skylight while everyone finished jigsaw puzzles at the oak table.",
    # Technology & engineering (20 sentences)
    "Modern fiber optic cables transmit pulses of infrared light across entire oceans with remarkably low signal loss.",
    "Software engineers reviewed the release checklist on 9 April 2026 before tagging version 2.4 for testing.",
    "A balanced battery management circuit monitors cell voltage and temperature during fast charging cycles.",
    "Offline navigation tools store compressed vector maps locally so hikers never depend on cellular coverage.",
    "Thermal paste bridges microscopic gaps between a processor lid and the aluminum cooling fin assembly.",
    "The clinic portal posts appointment reminders at 8:30 a.m. and lists parking instructions for first-time guests.",
    "Automated regression suites catch subtle formatting errors within seconds of saving a modified source file.",
    "Low-power radio beacons help warehouse scanners track pallet locations across large concrete storage bays.",
    "Dr. Owen Brooks compared three portable microphone arrays inside an echo-treated listening room.",
    "Solid-state drives contain no spinning platters, allowing laptops to wake reliably in less than two seconds.",
    "The annual cloud storage plan costs $59.99 and includes encrypted backups for up to five family devices.",
    "Acoustic engineers place angled foam panels along studio walls to damp harsh mid-frequency reflections.",
    "Version control logs preserve a clear history of every bug fix, design decision, and performance tuning pass.",
    "Precision torque wrenches prevent mechanics from over-tightening aluminum bolts on bicycle frames and wheel hubs.",
    "Public transit screens refresh arrival estimates every 15 seconds using live satellite positioning feeds.",
    "Clean documentation explains both expected inputs and failure modes so new contributors can work with confidence.",
    "Backup generators automatically transfer essential hospital circuits within moments of a utility grid outage.",
    "A compact desktop monitor running at 120 hertz renders scrolling text smoothly and reduces eye strain.",
    "Speech systems convert ordinary written prose into natural rhythms, clear pauses, and consistent vocal tone.",
    "Encryption keys stay protected inside dedicated hardware modules that refuse to export raw secret material.",
    # Mixed prose with dates, times, prices, names & abbreviations (20 sentences)
    "Please drop off the signed equipment form at Room 302 before 11:45 a.m. on 15 November 2025.",
    "The bookstore order came to $28.60 including tax, with free local delivery promised by Friday evening.",
    "Mr. Daniel Foster arrived early from Chicago and waited inside the bright atrium near the fountain.",
    "Evening ferry service runs every 45 minutes between 5:30 p.m. and 10:00 p.m. during the summer season.",
    "Two ceramic mixing bowls and a wooden spoon cost $41.20 at the Saturday estate sale downtown.",
    "Dr. Priya Nair confirmed that the lab samples reached the cold room intact at 2:20 p.m.",
    "Our neighborhood association planted 36 native shrubs along Oak Street on 18 March 2026.",
    "Regular admission for seniors is $8.50, and guided greenhouse tours begin promptly at 1:00 p.m.",
    "Ms. Laura Bennett drafted the budget summary using quarterly figures from the regional transit office.",
    "Each insulated travel mug holds 16 ounces and keeps herbal tea warm through long winter commutes.",
    "The hardware team reserved Conference Room B from 9:00 a.m. until 10:30 a.m. for the design review.",
    "We found a vintage brass desk lamp priced at $55.00 tucked behind tall stacks of hardcover novels.",
    "Capt. Samuel Wright logged steady westerly winds and calm seas throughout the morning watch.",
    "Bicycle tune-ups at the cooperative shop start at $24.95, excluding replacement cables or brake pads.",
    "Fresh snow accumulated 14 centimeters overnight, closing the upper ski lift until 10:00 a.m.",
    "The community pool opens on 25 May 2026 and offers morning lap lanes starting at 6:30 a.m.",
    "Mr. Arthur Hughes checked the greenhouse thermometer twice daily to protect young tomato seedlings from frost.",
    "A dozen pasture-raised eggs cost $5.40 at the farm stand just past the covered timber bridge.",
    "Engineering interns presented their solar lantern prototypes on 7 August 2026 to enthusiastic faculty judges.",
    "Keep spare AA batteries, a crank radio, and bottled water stored neatly inside the basement utility cabinet.",
    # Additional everyday & science prose to exceed 2,000 words comfortably (15 sentences)
    "Quiet libraries invite steady reading by pairing soft natural daylight with wide wooden desks and sturdy chairs.",
    "Small sailing boats tack back and forth against a brisk harbor wind to reach the distant mooring buoy.",
    "Clean kitchen sponges should be replaced regularly and dried thoroughly on a ventilated rack between uses.",
    "Evening clouds turned soft apricot and slate blue as the autumn sun dipped behind the cedar ridge.",
    "Clear road markings and bright pedestrian beacons reduce crosswalk conflicts near busy elementary schools.",
    "Copper gutters resist coastal corrosion and gradually develop a muted green patina over several rainy winters.",
    "Volunteers sorted donated wool coats by size and packed clean cardboard boxes for the winter shelter drive.",
    "A gentle simmer blends broth, bay leaf, thyme, and root vegetables into a rich comforting soup.",
    "Stained glass windows cast shifting pools of amber and cobalt light across the stone sanctuary floor.",
    "Carpenters measure twice with a steel tape before cutting hardwood trim at precise forty-five-degree angles.",
    "Rain gauges placed in open yards give more accurate weekly totals than gauges sheltered beneath broad maples.",
    "Early risers often spot herons standing motionless among shallow reeds along the quiet eastern cove.",
    "Handwritten postcards carry a quiet charm that quick digital notes rarely manage to match.",
    "Cedar kindling catches quickly beneath dry split birch logs, warming the cabin chimney within ten minutes.",
    "Patient editing turns rough first drafts into crisp, readable paragraphs that respect the reader's time.",
)

# Conservative British -> American spelling folding for spelling-normalized WER.
US_UK_SPELLING_MAP: dict[str, str] = {
    "aeroplane": "airplane",
    "aluminium": "aluminum",
    "amongst": "among",
    "analyse": "analyze",
    "analysed": "analyzed",
    "analysing": "analyzing",
    "afterwards": "afterward",
    "backwards": "backward",
    "behaviour": "behavior",
    "burnt": "burned",
    "cancelled": "canceled",
    "cancelling": "canceling",
    "catalogue": "catalog",
    "catalogued": "cataloged",
    "centre": "center",
    "centres": "centers",
    "cheque": "check",
    "colour": "color",
    "colours": "colors",
    "coloured": "colored",
    "counsellor": "counselor",
    "defence": "defense",
    "dialogue": "dialog",
    "draught": "draft",
    "dreamt": "dreamed",
    "favour": "favor",
    "favourite": "favorite",
    "flavour": "flavor",
    "forwards": "forward",
    "grey": "gray",
    "harbour": "harbor",
    "harbours": "harbors",
    "honour": "honor",
    "jewellery": "jewelry",
    "kilometre": "kilometer",
    "kilometres": "kilometers",
    "labelled": "labeled",
    "labelling": "labeling",
    "labour": "labor",
    "learnt": "learned",
    "licence": "license",
    "litre": "liter",
    "litres": "liters",
    "metre": "meter",
    "metres": "meters",
    "modelling": "modeling",
    "neighbour": "neighbor",
    "neighbours": "neighbors",
    "neighbourhood": "neighborhood",
    "organise": "organize",
    "organised": "organized",
    "plough": "plow",
    "practise": "practice",
    "programme": "program",
    "realise": "realize",
    "realised": "realized",
    "recognise": "recognize",
    "recognised": "recognized",
    "spelt": "spelled",
    "sulphur": "sulfur",
    "theatre": "theater",
    "towards": "toward",
    "traveller": "traveler",
    "travellers": "travelers",
    "travelling": "traveling",
    "travelled": "traveled",
    "tyre": "tire",
    "tyres": "tires",
    "whilst": "while",
}

ABBREV_MAP: dict[str, str] = {
    "dr": "doctor",
    "mr": "mister",
    "mrs": "missus",
    "ms": "miss",
    "prof": "professor",
    "capt": "captain",
}

_PUNCT_KEEP_APOS_RE = re.compile(r"[^\w\s']")
_APOS_EDGE_RE = re.compile(r"(?:^'+|'+$)")
_HYPHEN_RE = re.compile(r"[-–—/]+")
_AM_PM_RE = re.compile(r"\b([ap])\.m\.?", re.IGNORECASE)
_TIME_RE = re.compile(r"\b(\d{1,2})[:.](\d{2})\s*([ap])\.?m\.?\b", re.IGNORECASE)
_TIME_PLAIN_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_COMMA_NUM_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_DOLLAR_RE = re.compile(r"\$(\d+(?:\.\d{1,2})?)")
_MONTHS_PATTERN = (
    r"january|february|march|april|may|june|july|august|september|october|november|december"
)
_DATE_DAY_OF_MONTH_RE = re.compile(
    rf"\b(?:the\s+)?([1-9]|[12]\d|3[01])(?:st|nd|rd|th)\s+(?:of\s+)?({_MONTHS_PATTERN})\b",
    re.IGNORECASE,
)
_DATE_MONTH_DAY_RE = re.compile(
    rf"\b({_MONTHS_PATTERN})\s+(?:the\s+)?([1-9]|[12]\d|3[01])(?:st|nd|rd|th)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WerResult:
    ref_words: int
    hyp_words: int
    substitutions: int
    deletions: int
    insertions: int
    wer_pct: float
    mismatches: list[tuple[str, str, str]]

    def to_dict(self, max_mismatches: int = 20) -> dict[str, Any]:
        return {
            "ref_words": self.ref_words,
            "hyp_words": self.hyp_words,
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "wer_pct": round(self.wer_pct, 4),
            "top_mismatches": [
                {"op": op, "ref": ref, "hyp": hyp} for op, ref, hyp in self.mismatches[:max_mismatches]
            ],
        }


def tokenize_raw(text: str) -> list[str]:
    """Basic lowercase + punctuation strip tokenizer (no spelling or form folding)."""
    cleaned = _HYPHEN_RE.sub(" ", text.lower())
    cleaned = _PUNCT_KEEP_APOS_RE.sub(" ", cleaned)
    tokens: list[str] = []
    for tok in cleaned.split():
        tok = _APOS_EDGE_RE.sub("", tok)
        if tok:
            tokens.append(tok)
    return tokens


def tokenize_normalized(text: str) -> list[str]:
    """Lowercase + punctuation strip + conservative US/UK spelling & abbreviation folding."""
    s = text.lower()
    s = _COMMA_NUM_RE.sub("", s)
    s = _TIME_RE.sub(lambda m: f"{m.group(1)} {m.group(2)} {m.group(3)}m", s)
    s = _TIME_PLAIN_RE.sub(lambda m: f"{m.group(1)} {m.group(2)}", s)
    s = _AM_PM_RE.sub(lambda m: f"{m.group(1)}m", s)
    s = _DOLLAR_RE.sub(lambda m: f" {m.group(1)} dollars ", s)
    s = _HYPHEN_RE.sub(" ", s)
    s = _PUNCT_KEEP_APOS_RE.sub(" ", s)

    tokens: list[str] = []
    for raw_tok in s.split():
        tok = _APOS_EDGE_RE.sub("", raw_tok)
        if not tok:
            continue
        tok = ABBREV_MAP.get(tok, tok)
        tok = US_UK_SPELLING_MAP.get(tok, tok)
        if tok == "o'clock":
            tok = "oclock"
        tokens.append(tok)
    return tokens


def fold_date_phrases(text: str) -> str:
    """Fold spoken ordinal date forms (e.g. 'the 3rd of May', 'May 3rd') to plain day+month."""
    s = _DATE_DAY_OF_MONTH_RE.sub(r"\1 \2", text)
    return _DATE_MONTH_DAY_RE.sub(r"\1 \2", s)


def tokenize_normalized_nodate(text: str) -> list[str]:
    """Normalized tokenization plus symmetric date-phrasing folding."""
    return tokenize_normalized(fold_date_phrases(text))


def compute_wer(ref_tokens: list[str], hyp_tokens: list[str]) -> WerResult:
    """Compute Levenshtein word alignment (substitutions, deletions, insertions, WER%)."""
    n = len(ref_tokens)
    m = len(hyp_tokens)

    if n == 0:
        if m == 0:
            return WerResult(0, 0, 0, 0, 0, 0.0, [])
        mismatches = [("ins", "", h) for h in hyp_tokens]
        return WerResult(0, m, 0, 0, m, 100.0, mismatches)

    # DP table of costs and backpointers: 0=match/sub, 1=del, 2=ins.
    # For ~2,200 words, use compact bytearray backpointers + two rolling cost rows.
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    bt = [bytearray(m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        bt[0][j] = 2

    for i in range(1, n + 1):
        r_tok = ref_tokens[i - 1]
        curr[0] = i
        bt_row = bt[i]
        bt_row[0] = 1
        for j in range(1, m + 1):
            cost_sub = prev[j - 1] + (0 if r_tok == hyp_tokens[j - 1] else 1)
            cost_del = prev[j] + 1
            cost_ins = curr[j - 1] + 1
            if cost_sub <= cost_del and cost_sub <= cost_ins:
                curr[j] = cost_sub
                bt_row[j] = 0
            elif cost_del <= cost_ins:
                curr[j] = cost_del
                bt_row[j] = 1
            else:
                curr[j] = cost_ins
                bt_row[j] = 2
        prev, curr = curr, prev

    subs = 0
    dels = 0
    inss = 0
    mismatches_rev: list[tuple[str, str, str]] = []
    i = n
    j = m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 0:
            r_tok = ref_tokens[i - 1]
            h_tok = hyp_tokens[j - 1]
            if r_tok != h_tok:
                subs += 1
                mismatches_rev.append(("sub", r_tok, h_tok))
            i -= 1
            j -= 1
        elif op == 1:
            dels += 1
            mismatches_rev.append(("del", ref_tokens[i - 1], ""))
            i -= 1
        else:
            inss += 1
            mismatches_rev.append(("ins", "", hyp_tokens[j - 1]))
            j -= 1

    mismatches_rev.reverse()
    wer_pct = 100.0 * (subs + dels + inss) / n
    return WerResult(
        ref_words=n,
        hyp_words=m,
        substitutions=subs,
        deletions=dels,
        insertions=inss,
        wer_pct=wer_pct,
        mismatches=mismatches_rev,
    )


def summarize_mismatches(mismatches: list[tuple[str, str, str]], limit: int = 20) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str, str], int] = {}
    for item in mismatches:
        counts[item] = counts.get(item, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1], kv[0][2]))
    return [
        {"op": op, "ref": ref, "hyp": hyp, "count": cnt}
        for (op, ref, hyp), cnt in ranked[:limit]
    ]


def corpus_text() -> str:
    return "\n".join(CORPUS_SENTENCES) + "\n"


def load_wav_mono_float32_16k(wav_path: Path) -> tuple[Any, float, int]:
    """Decode mono PCM16 WAV with stdlib wave + numpy and linear-resample to 16 kHz float32."""
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getcomptype() != "NONE":
            raise ValueError(f"unsupported compressed WAV in {wav_path}")
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if channels != 1 or sampwidth != 2:
        raise ValueError(f"expected mono PCM16 WAV, got ch={channels} sampwidth={sampwidth} in {wav_path}")
    if sr <= 0 or n_frames <= 0:
        raise ValueError(f"invalid WAV rate/length sr={sr} frames={n_frames} in {wav_path}")

    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) * (1.0 / 32768.0)
    duration_s = float(pcm.shape[0]) / float(sr)

    if sr == TARGET_SR:
        return pcm, duration_s, sr

    out_len = max(1, round(pcm.shape[0] * (float(TARGET_SR) / float(sr))))
    x_old = np.linspace(0.0, float(pcm.shape[0] - 1), num=pcm.shape[0], dtype=np.float64)
    x_new = np.linspace(0.0, float(pcm.shape[0] - 1), num=out_len, dtype=np.float64)
    resampled = np.interp(x_new, x_old, pcm).astype(np.float32)
    return resampled, duration_s, sr


def load_whisper_model(model_name: str = DEFAULT_WHISPER_MODEL) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device="cpu", compute_type="int8", local_files_only=True)


def transcribe_wav(model: Any, wav_path: Path) -> dict[str, Any]:
    """Transcribe WAV via numpy array (no external container decoder)."""
    t0 = time.monotonic()
    audio16, audio_s, orig_sr = load_wav_mono_float32_16k(wav_path)
    segments, _info = model.transcribe(
        audio16,
        beam_size=1,
        language="en",
        vad_filter=False,
        condition_on_previous_text=False,
    )
    texts = [seg.text.strip() for seg in segments if seg.text.strip()]
    transcript = " ".join(texts)
    asr_s = time.monotonic() - t0
    return {
        "wav": str(wav_path),
        "sample_rate": orig_sr,
        "audio_s": round(audio_s, 3),
        "asr_s": round(asr_s, 3),
        "segments": len(texts),
        "transcript": transcript,
    }


def _score_section(res: WerResult) -> dict[str, Any]:
    return {
        "ref_words": res.ref_words,
        "hyp_words": res.hyp_words,
        "substitutions": res.substitutions,
        "deletions": res.deletions,
        "insertions": res.insertions,
        "wer_pct": round(res.wer_pct, 4),
        "top_mismatches": summarize_mismatches(res.mismatches, limit=25),
    }


def _best_sentence_recall(
    sent_toks: list[str],
    hyp_tokens: list[str],
    hyp_positions: dict[str, list[int]],
) -> float:
    """Compute best in-order token recall of one sentence anywhere in ``hyp_tokens``."""
    n_ref = len(sent_toks)
    n_hyp = len(hyp_tokens)
    if n_ref == 0:
        return 1.0
    if n_hyp == 0:
        return 0.0

    stride = max(1, n_ref // 2)
    margin = max(4, n_ref // 2)
    seen_buckets: set[int] = set()
    candidates: list[int] = []
    for r_idx, tok in enumerate(sent_toks):
        positions = hyp_positions.get(tok)
        if not positions:
            continue
        # Skip ultra-frequent stopword anchors when rarer tokens exist later.
        if len(positions) > 80 and n_ref > 2:
            continue
        for pos in positions:
            est = max(0, pos - r_idx)
            bucket = est // stride
            if bucket not in seen_buckets:
                seen_buckets.add(bucket)
                candidates.append(est)

    if not candidates:
        for r_idx, tok in enumerate(sent_toks):
            for pos in hyp_positions.get(tok, ()):
                est = max(0, pos - r_idx)
                bucket = est // stride
                if bucket not in seen_buckets:
                    seen_buckets.add(bucket)
                    candidates.append(est)

    best_matched = 0
    for start_est in candidates:
        lo = max(0, start_est - margin)
        hi = min(n_hyp, start_est + n_ref + margin + 4)
        matcher = difflib.SequenceMatcher(None, sent_toks, hyp_tokens[lo:hi], autojunk=False)
        matched = sum(b.size for b in matcher.get_matching_blocks())
        if matched > best_matched:
            best_matched = matched
            if best_matched == n_ref:
                break
    return best_matched / n_ref


def _count_non_overlapping(tokens: list[str], pattern: tuple[str, ...]) -> int:
    plen = len(pattern)
    if plen == 0 or len(tokens) < plen:
        return 0
    hits = 0
    i = 0
    limit = len(tokens) - plen
    while i <= limit:
        if tuple(tokens[i : i + plen]) == pattern:
            hits += 1
            i += plen
        else:
            i += 1
    return hits


def check_sentence_coverage(ref_sentences: list[str], hyp_text: str) -> dict[str, Any]:
    """Check each reference sentence independently against the full transcript for drops and loops.

    Uses normalized token sequences (``tokenize_normalized_nodate``) to flag:
      - ``missing_sentences``: 0-based indices of non-empty reference sentences whose
        best-window matched normalized word recall anywhere in ``hyp_text`` is ``< 0.50``.
      - ``repeated_sentences``: 0-based indices of non-empty reference sentences
        containing a distinctive 5-gram (or full sentence for 2-4 word sentences,
        occurring only once across the reference corpus) that appears ``>= 2``
        non-overlapping times in ``hyp_text``.
    """
    sent_toks: list[list[str]] = []
    for sent in ref_sentences:
        toks = tokenize_normalized_nodate(sent)
        if toks:
            sent_toks.append(toks)

    total = len(sent_toks)
    if total == 0:
        return {
            "total_sentences": 0,
            "missing_sentences": [],
            "repeated_sentences": [],
            "missing_count": 0,
            "repeated_count": 0,
        }

    hyp_tokens = tokenize_normalized_nodate(hyp_text)
    if not hyp_tokens:
        missing_all = list(range(total))
        return {
            "total_sentences": total,
            "missing_sentences": missing_all,
            "repeated_sentences": [],
            "missing_count": total,
            "repeated_count": 0,
        }

    hyp_positions: dict[str, list[int]] = {}
    for pos, tok in enumerate(hyp_tokens):
        hyp_positions.setdefault(tok, []).append(pos)

    missing_sentences = [
        idx
        for idx, toks in enumerate(sent_toks)
        if _best_sentence_recall(toks, hyp_tokens, hyp_positions) < SENTENCE_MISSING_RECALL_THRESHOLD
    ]

    # Count 5-grams across all reference sentences to identify distinctive ones.
    n = SENTENCE_REPEAT_NGRAM_SIZE
    ref_ngram_counts: dict[tuple[str, ...], int] = {}
    for toks in sent_toks:
        for i in range(len(toks) - n + 1):
            ng = tuple(toks[i : i + n])
            ref_ngram_counts[ng] = ref_ngram_counts.get(ng, 0) + 1

    # Track non-overlapping occurrences in hyp_tokens for distinctive ref 5-grams only.
    hyp_ngram_hits: dict[tuple[str, ...], int] = {}
    hyp_ngram_next_allowed: dict[tuple[str, ...], int] = {}
    for j in range(len(hyp_tokens) - n + 1):
        ng = tuple(hyp_tokens[j : j + n])
        if ref_ngram_counts.get(ng) != 1:
            continue
        if j >= hyp_ngram_next_allowed.get(ng, 0):
            hyp_ngram_hits[ng] = hyp_ngram_hits.get(ng, 0) + 1
            hyp_ngram_next_allowed[ng] = j + n

    # Flat reference list for checking uniqueness of short (< 5 word) sentences.
    ref_flat: list[str] = [tok for toks in sent_toks for tok in toks]

    repeated_sentences: list[int] = []
    for idx, toks in enumerate(sent_toks):
        if len(toks) >= n:
            for i in range(len(toks) - n + 1):
                ng = tuple(toks[i : i + n])
                if ref_ngram_counts.get(ng) == 1 and hyp_ngram_hits.get(ng, 0) >= 2:
                    repeated_sentences.append(idx)
                    break
        elif len(toks) >= 2:
            pat = tuple(toks)
            if (
                _count_non_overlapping(ref_flat, pat) == 1
                and _count_non_overlapping(hyp_tokens, pat) >= 2
            ):
                repeated_sentences.append(idx)

    return {
        "total_sentences": total,
        "missing_sentences": missing_sentences,
        "repeated_sentences": repeated_sentences,
        "missing_count": len(missing_sentences),
        "repeated_count": len(repeated_sentences),
    }


def _import_sound_check() -> Any:
    """Import sibling pure-stdlib sound_check module regardless of cwd/sys.path."""
    try:
        import sound_check as mod
        return mod
    except ImportError:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        import sound_check as mod
        return mod


def summarize_sound_check(sc_res: dict[str, Any]) -> dict[str, Any]:
    """Extract compact acoustic health summary from sound_check.evaluate_audio()."""
    metrics = sc_res.get("metrics", {})
    return {
        "passed": bool(sc_res.get("passed", False)),
        "failed_checks": list(sc_res.get("failed_checks", [])),
        "overall_rms_db": metrics.get("overall_rms_db"),
        "peak_db": metrics.get("peak_db"),
        "clipped_samples": metrics.get("clipped_samples"),
        "clip_ratio": metrics.get("clip_ratio"),
        "click_count": metrics.get("click_count"),
        "snr_db": metrics.get("snr_db"),
        "max_internal_silence_s": metrics.get("max_internal_silence_s"),
    }


def score_transcript(ref_text: str, hyp_text: str) -> dict[str, Any]:
    """Score full transcript WER plus per-line sentence coverage (one sentence per line)."""
    raw_res = compute_wer(tokenize_raw(ref_text), tokenize_raw(hyp_text))
    norm_res = compute_wer(tokenize_normalized(ref_text), tokenize_normalized(hyp_text))
    nodate_res = compute_wer(
        tokenize_normalized_nodate(ref_text),
        tokenize_normalized_nodate(hyp_text),
    )
    ref_sentences = [line for line in ref_text.splitlines() if line.strip()]
    return {
        "raw": _score_section(raw_res),
        "norm": _score_section(norm_res),
        "norm_nodate": _score_section(nodate_res),
        "sentence_coverage": check_sentence_coverage(ref_sentences, hyp_text),
    }


def format_markdown_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Model | Ref Words | Hyp Words | S / D / I (raw) | Raw WER% | S / D / I (norm) | Norm WER% | S / D / I (no-date) | No-Date WER% | Miss/Rep | Sound | Audio (s) | Synth (s) | RTF |",
        "| --- | ---: | ---: | :---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for entry in results:
        label = entry["label"]
        raw = entry["score"]["raw"]
        norm = entry["score"]["norm"]
        nodate = entry["score"]["norm_nodate"]
        cov = entry["score"].get("sentence_coverage") or entry.get("sentence_coverage")
        miss_rep_str = f"{cov['missing_count']}/{cov['repeated_count']}" if isinstance(cov, dict) else "-"
        snd = entry.get("sound_check")
        if isinstance(snd, dict):
            if snd.get("passed"):
                sound_str = "PASS"
            else:
                failed = ",".join(str(x) for x in snd.get("failed_checks", []))
                sound_str = f"FAIL({failed})" if failed else "FAIL"
        else:
            sound_str = "-"
        audio_s = entry.get("audio_s", 0.0)
        synth_s = entry.get("synth_s")
        synth_str = f"{synth_s:.2f}" if isinstance(synth_s, (int, float)) else "-"
        rtf_str = f"{(synth_s / audio_s):.3f}" if isinstance(synth_s, (int, float)) and audio_s > 0 else "-"
        raw_sdi = f"{raw['substitutions']}/{raw['deletions']}/{raw['insertions']}"
        norm_sdi = f"{norm['substitutions']}/{norm['deletions']}/{norm['insertions']}"
        nodate_sdi = f"{nodate['substitutions']}/{nodate['deletions']}/{nodate['insertions']}"
        lines.append(
            f"| {label} | {raw['ref_words']} | {raw['hyp_words']} | {raw_sdi} | {raw['wer_pct']:.2f}% "
            f"| {norm_sdi} | {norm['wer_pct']:.2f}% | {nodate_sdi} | {nodate['wer_pct']:.2f}% "
            f"| {miss_rep_str} | {sound_str} | {audio_s:.1f} | {synth_str} | {rtf_str} |"
        )
    return "\n".join(lines)


def run_self_test() -> int:
    # 1. Exact match -> 0% WER
    res = compute_wer(["hello", "world", "today"], ["hello", "world", "today"])
    assert res.wer_pct == 0.0
    assert (res.substitutions, res.deletions, res.insertions) == (0, 0, 0)
    assert res.mismatches == []

    # 2. Single substitution
    res = compute_wer(["the", "quick", "brown", "fox"], ["the", "slow", "brown", "fox"])
    assert (res.substitutions, res.deletions, res.insertions) == (1, 0, 0)
    assert abs(res.wer_pct - 25.0) < 1e-9
    assert res.mismatches == [("sub", "quick", "slow")]

    # 3. Single deletion
    res = compute_wer(["one", "two", "three", "four"], ["one", "three", "four"])
    assert (res.substitutions, res.deletions, res.insertions) == (0, 1, 0)
    assert abs(res.wer_pct - 25.0) < 1e-9
    assert res.mismatches == [("del", "two", "")]

    # 4. Single insertion
    res = compute_wer(["one", "two"], ["one", "extra", "two"])
    assert (res.substitutions, res.deletions, res.insertions) == (0, 0, 1)
    assert abs(res.wer_pct - 50.0) < 1e-9
    assert res.mismatches == [("ins", "", "extra")]

    # 5. Mixed S/D/I (anchors ensure unique optimal alignment)
    res = compute_wer(
        ["a", "b", "c", "d", "e", "f", "g"],
        ["a", "x", "c", "e", "f", "g", "y"],
    )
    assert res.substitutions == 1
    assert res.deletions == 1
    assert res.insertions == 1
    assert abs(res.wer_pct - (300.0 / 7.0)) < 1e-9

    # 6. Empty edge cases
    assert compute_wer([], []).wer_pct == 0.0
    assert compute_wer([], ["hi"]).insertions == 1

    # 7. Raw vs normalized tokenization
    raw_ref = tokenize_raw("Colourful grey theatres, Dr. Bennett said at 9:30 a.m.")
    raw_hyp = tokenize_raw("Colorful gray theaters, doctor Bennett said at 9 30 am.")
    assert raw_ref != raw_hyp

    norm_ref = tokenize_normalized("The colour of the grey theatre was 12 kilometres; Dr. Bennett arrived at 9:30 a.m.")
    norm_hyp = tokenize_normalized("The color of the gray theater was 12 kilometers, Doctor Bennett arrived at 9:30 am.")
    assert norm_ref == norm_hyp, f"mismatch:\n{norm_ref}\n{norm_hyp}"

    norm_price_ref = tokenize_normalized("It costs $14.95 today.")
    norm_price_hyp = tokenize_normalized("It costs 14.95 dollars today.")
    assert norm_price_ref == norm_price_hyp, f"price mismatch: {norm_price_ref} vs {norm_price_hyp}"

    # 7b. Date-folded normalized scoring (symmetric, preserves non-date ordinals & raw/norm columns)
    date_ref = "The board met on 3 May 2026 and again on October 14, 2025 for the 3rd of two votes."
    date_hyp = "The board met on the 3rd of May, 2026 and again on October 14th, 2025 for the 3rd of two votes."
    date_score = score_transcript(date_ref, date_hyp)
    assert date_score["raw"]["wer_pct"] > 0.0
    assert date_score["norm"]["wer_pct"] > 0.0
    assert date_score["norm_nodate"]["wer_pct"] == 0.0, f"expected 0% no-date WER, got {date_score['norm_nodate']}"
    assert tokenize_normalized_nodate("the 22nd of September 2026") == ["22", "september", "2026"]
    assert tokenize_normalized_nodate("May the 1st, 2026") == ["may", "1", "2026"]
    assert tokenize_normalized_nodate("the 3rd of two items") == ["the", "3rd", "of", "two", "items"]
    md_preview = format_markdown_table(
        [{"label": "test", "score": date_score, "audio_s": 10.0, "synth_s": 1.0}]
    )
    assert "Raw WER%" in md_preview and "Norm WER%" in md_preview and "No-Date WER%" in md_preview

    # 8. Built-in corpus determinism & word count
    text1 = corpus_text()
    text2 = corpus_text()
    assert text1 == text2
    raw_words = tokenize_raw(text1)
    assert len(raw_words) >= 2000, f"expected >= 2000 words, got {len(raw_words)}"
    assert len(CORPUS_SENTENCES) >= 100

    # 9. Verify summarize_mismatches ordering
    summary = summarize_mismatches(
        [("sub", "a", "b"), ("sub", "c", "d"), ("sub", "a", "b")],
        limit=2,
    )
    assert summary[0] == {"op": "sub", "ref": "a", "hyp": "b", "count": 2}
    assert len(summary) == 2

    # 10. Sentence coverage: exact match, dropped sentence, repeated sentence,
    # common short phrases must not false-positive.
    cov_refs = [
        "Ocean tides follow the gravitational pull of the moon every day.",
        "During the spring melt, cold runoff from mountain ridges feeds clear rivers.",
        "Honeybees navigate between wildflowers and their hive by tracking polarized sunlight.",
        "Volcanic basalt cools rapidly when lava meets coastal water along the shore.",
    ]
    cov_exact = check_sentence_coverage(cov_refs, " ".join(cov_refs))
    assert cov_exact == {
        "total_sentences": 4,
        "missing_sentences": [],
        "repeated_sentences": [],
        "missing_count": 0,
        "repeated_count": 0,
    }, f"unexpected exact coverage: {cov_exact}"

    # Drop sentence index 1.
    hyp_dropped = " ".join([cov_refs[0], cov_refs[2], cov_refs[3]])
    cov_drop = check_sentence_coverage(cov_refs, hyp_dropped)
    assert cov_drop["total_sentences"] == 4
    assert cov_drop["missing_sentences"] == [1], f"expected [1], got {cov_drop}"
    assert cov_drop["missing_count"] == 1
    assert cov_drop["repeated_sentences"] == []
    assert cov_drop["repeated_count"] == 0

    # Duplicate sentence index 2.
    hyp_dup = " ".join([cov_refs[0], cov_refs[1], cov_refs[2], cov_refs[2], cov_refs[3]])
    cov_dup = check_sentence_coverage(cov_refs, hyp_dup)
    assert cov_dup["total_sentences"] == 4
    assert cov_dup["missing_sentences"] == []
    assert cov_dup["repeated_sentences"] == [2], f"expected [2], got {cov_dup}"
    assert cov_dup["repeated_count"] == 1

    # Common short phrases (2-4 words) AND non-distinctive >=5-word phrases shared across
    # multiple reference sentences must NOT false-positive as repeated.
    common_refs = [
        "At the end of the day, the blue bird sat on the fence beside the garden.",
        "At the end of the day, the red fox walked on the trail near the river.",
        "In the morning, the green frog jumped into the clear pond under the willow.",
    ]
    cov_common = check_sentence_coverage(common_refs, " ".join(common_refs))
    assert cov_common["missing_sentences"] == [], f"unexpected missing: {cov_common}"
    assert cov_common["repeated_sentences"] == [], f"false-positive repeat: {cov_common}"

    # Reordered / prefix-sharing sentences present in hyp must NOT be falsely flagged missing.
    prefix_refs = ["The cat sat.", "Orange apples and green pears.", "The cat sat on the mat."]
    cov_prefix = check_sentence_coverage(
        prefix_refs, "The cat sat on the mat. Orange apples and green pears."
    )
    assert cov_prefix["missing_sentences"] == [], f"false missing on prefix/reorder: {cov_prefix}"

    hyp_swapped = " ".join([cov_refs[1], cov_refs[0], cov_refs[2], cov_refs[3]])
    cov_swapped = check_sentence_coverage(cov_refs, hyp_swapped)
    assert cov_swapped["missing_sentences"] == [], f"false missing on swap: {cov_swapped}"

    # Short repeated sentence (< 5 words) must be caught.
    short_refs = ["The cat sat on the mat.", "Hello world."]
    cov_short_rep = check_sentence_coverage(
        short_refs, "Hello world. Hello world. The cat sat on the mat."
    )
    assert cov_short_rep["repeated_sentences"] == [1], f"missed short repeat: {cov_short_rep}"

    # Empty transcript marks all sentences missing with 0 repeated.
    cov_empty = check_sentence_coverage(cov_refs, "")
    assert cov_empty["missing_sentences"] == [0, 1, 2, 3]
    assert cov_empty["missing_count"] == 4
    assert cov_empty["repeated_sentences"] == []

    # Empty ref_sentences handles gracefully.
    cov_no_ref = check_sentence_coverage(["", "   "], "some transcript")
    assert cov_no_ref["total_sentences"] == 0
    assert cov_no_ref["missing_count"] == 0
    assert cov_no_ref["repeated_count"] == 0

    # Markdown table includes Miss/Rep and Sound columns alongside WER columns.
    full_cov_score = score_transcript("\n".join(cov_refs), hyp_dropped)
    assert full_cov_score["sentence_coverage"]["missing_sentences"] == [1]
    md_full = format_markdown_table(
        [
            {
                "label": "pass-entry",
                "score": full_cov_score,
                "sound_check": {"passed": True, "failed_checks": []},
                "audio_s": 12.0,
                "synth_s": 2.0,
            },
            {
                "label": "fail-entry",
                "score": full_cov_score,
                "sound_check": {"passed": False, "failed_checks": ["clicks", "snr"]},
                "audio_s": 12.0,
                "synth_s": 2.0,
            },
        ]
    )
    assert "Miss/Rep" in md_full and "Sound" in md_full
    assert "| 1/0 | PASS |" in md_full
    assert "| 1/0 | FAIL(clicks,snr) |" in md_full

    print(
        f"word_check self-test PASSED "
        f"(sentences={len(CORPUS_SENTENCES)}, raw_words={len(raw_words)}, "
        f"norm_words={len(tokenize_normalized(text1))})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ASR word-error-rate checker and deterministic 2,000-word corpus generator for siren."
    )
    parser.add_argument("--self-test", action="store_true", help="Run unit tests without loading models.")
    parser.add_argument("--write-corpus", type=Path, default=None, help="Write deterministic corpus to path.")
    parser.add_argument("--transcribe", type=Path, default=None, help="Transcribe a mono PCM16 WAV file.")
    parser.add_argument("--text-file", type=Path, default=None, help="Reference text file for scoring.")
    parser.add_argument("--score-batch", type=Path, default=None, help="JSON file describing WAV entries to score.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional Markdown summary output path.")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_WHISPER_MODEL,
        help=f"Local faster-whisper model name (default: {DEFAULT_WHISPER_MODEL}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.write_corpus is not None:
        text = corpus_text()
        args.write_corpus.parent.mkdir(parents=True, exist_ok=True)
        args.write_corpus.write_text(text, encoding="utf-8")
        print(
            json.dumps(
                {
                    "path": str(args.write_corpus),
                    "sentences": len(CORPUS_SENTENCES),
                    "raw_words": len(tokenize_raw(text)),
                    "norm_words": len(tokenize_normalized(text)),
                }
            )
        )
        return 0

    if args.transcribe is not None:
        model = load_whisper_model(args.model)
        result = transcribe_wav(model, args.transcribe)
        if args.text_file is not None:
            ref_text = args.text_file.read_text(encoding="utf-8")
            result["score"] = score_transcript(ref_text, result["transcript"])
        payload = json.dumps(result, indent=2)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return 0

    if args.score_batch is not None:
        spec = json.loads(args.score_batch.read_text(encoding="utf-8"))
        ref_path = Path(spec["text_file"])
        ref_text = ref_path.read_text(encoding="utf-8")
        entries: list[dict[str, Any]] = spec["entries"]
        model = load_whisper_model(args.model)
        sound_check = _import_sound_check()
        results: list[dict[str, Any]] = []
        for item in entries:
            label = item["label"]
            wav_path = Path(item["wav"])
            print(f"[word-check] transcribing {label}: {wav_path}", file=sys.stderr, flush=True)
            tx = transcribe_wav(model, wav_path)
            sc = score_transcript(ref_text, tx["transcript"])
            # Evaluate pure acoustic health (WER is already reported in dedicated columns).
            sc_raw = sound_check.evaluate_audio(
                wav_path,
                tier="tier2",
                expected_sr=tx["sample_rate"],
            )
            snd_summary = summarize_sound_check(sc_raw)
            entry_out: dict[str, Any] = {
                "label": label,
                "wav": str(wav_path),
                "sample_rate": tx["sample_rate"],
                "audio_s": tx["audio_s"],
                "asr_s": tx["asr_s"],
                "synth_s": item.get("synth_s"),
                "segments": tx["segments"],
                "score": sc,
                "sound_check": snd_summary,
                "transcript": tx["transcript"],
            }
            if "transcript_out" in item:
                tx_path = Path(item["transcript_out"])
                tx_path.parent.mkdir(parents=True, exist_ok=True)
                tx_path.write_text(tx["transcript"] + "\n", encoding="utf-8")
            results.append(entry_out)
            raw = sc["raw"]
            norm = sc["norm"]
            nodate = sc["norm_nodate"]
            cov = sc["sentence_coverage"]
            snd_label = (
                "PASS"
                if snd_summary["passed"]
                else f"FAIL({','.join(snd_summary['failed_checks'])})"
            )
            print(
                f"[word-check] {label}: audio={tx['audio_s']:.1f}s asr={tx['asr_s']:.1f}s "
                f"raw_wer={raw['wer_pct']:.2f}% ({raw['substitutions']}/{raw['deletions']}/{raw['insertions']}) "
                f"norm_wer={norm['wer_pct']:.2f}% ({norm['substitutions']}/{norm['deletions']}/{norm['insertions']}) "
                f"nodate_wer={nodate['wer_pct']:.2f}% ({nodate['substitutions']}/{nodate['deletions']}/{nodate['insertions']}) "
                f"miss/rep={cov['missing_count']}/{cov['repeated_count']} "
                f"sound={snd_label}",
                file=sys.stderr,
                flush=True,
            )

        summary_obj = {
            "text_file": str(ref_path),
            "whisper_model": args.model,
            "results": results,
        }
        table = format_markdown_table(results)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8")
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(table + "\n", encoding="utf-8")
        print(table)
        return 0

    print("error: specify one of --self-test, --write-corpus, --transcribe, or --score-batch", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
