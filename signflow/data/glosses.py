"""Gloss annotations: loading, clean-up and the vocabulary used by CTC.

Beginner note: a *gloss* is the written name of a sign, e.g. "I HUNGRY".
CTC needs every gloss turned into an integer id, plus one extra id for the
special "blank" symbol. We reserve id 0 for blank (config.gloss.blank_index).
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from signflow.config import GlossConfig
from signflow.utils.common import normalize_sentence_key


def load_gloss_csv(path: Path) -> List[Tuple[str, str]]:
    """Return (sentence, raw gloss text) rows from the corpus CSV."""
    rows: List[Tuple[str, str]] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if [h.strip().lower() for h in header[:2]] != ["sentence", "sign glosses"]:
            raise ValueError(f"Unexpected gloss CSV header: {header}")
        for row in reader:
            if not row or not row[0].strip():
                continue
            if len(row) < 2:
                raise ValueError(f"Gloss CSV row without gloss: {row}")
            rows.append((row[0], row[1]))
    return rows


def raw_tokens(gloss_text: str) -> List[str]:
    """Split raw gloss text on whitespace only (no clean-up)."""
    return gloss_text.split()


def normalize_gloss(gloss_text: str, cfg: GlossConfig) -> List[str]:
    """Apply the clean-up rules and return the token list.

    Steps (each is listed in the draft table for approval):
      1. upper-case
      2. remove punctuation listed in cfg.strip_characters
      3. split on whitespace (this also removes double spaces)
      4. replace whole tokens via cfg.token_replacements
    """
    text = gloss_text.upper()
    table = str.maketrans("", "", cfg.strip_characters)
    tokens: List[str] = []
    for tok in text.split():
        # keep "(AGE)" intact: look the token up before stripping punctuation
        if tok in cfg.token_replacements:
            tokens.extend(cfg.token_replacements[tok].split())
            continue
        tok = tok.translate(table)
        if not tok:
            continue
        if tok in cfg.token_replacements:
            tokens.extend(cfg.token_replacements[tok].split())
        else:
            tokens.append(tok)
    return tokens


@dataclass
class GlossChange:
    sentence: str
    raw_gloss: str
    normalized: str
    changed: bool
    reasons: str


def describe_changes(rows: Iterable[Tuple[str, str]], cfg: GlossConfig) -> List[GlossChange]:
    """Build the human-readable draft table of every label change."""
    out: List[GlossChange] = []
    table = str.maketrans("", "", cfg.strip_characters)
    for sentence, raw in rows:
        norm = normalize_gloss(raw, cfg)
        reasons = []
        if raw != raw.strip() or re.search(r"\s{2,}", raw):
            reasons.append("extra spaces")
        if any(ch in raw for ch in cfg.strip_characters):
            reasons.append("punctuation removed")
        for tok in raw.upper().split():
            key = tok if tok in cfg.token_replacements else tok.translate(table)
            if key in cfg.token_replacements:
                reasons.append(f"{key} -> {cfg.token_replacements[key]}")
        out.append(
            GlossChange(
                sentence=sentence,
                raw_gloss=raw,
                normalized=" ".join(norm),
                changed=" ".join(raw.split()) != " ".join(norm),
                reasons="; ".join(dict.fromkeys(reasons)),
            )
        )
    return out


class Vocabulary:
    """Gloss <-> integer id mapping with the CTC blank at index 0."""

    def __init__(self, tokens: Sequence[str], blank_token: str = "<blank>", blank_index: int = 0):
        if blank_index != 0:
            raise ValueError("This code base assumes the CTC blank is index 0")
        uniq = sorted(set(tokens))
        if blank_token in uniq:
            raise ValueError(f"Gloss vocabulary must not contain the blank token {blank_token!r}")
        self.blank_token = blank_token
        self.blank_index = blank_index
        self.itos: List[str] = [blank_token] + uniq
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def num_glosses(self) -> int:
        return len(self.itos) - 1

    def encode(self, tokens: Sequence[str]) -> List[int]:
        missing = [t for t in tokens if t not in self.stoi]
        if missing:
            raise KeyError(f"Glosses not in vocabulary: {missing}")
        ids = [self.stoi[t] for t in tokens]
        if self.blank_index in ids:
            raise ValueError("A target sequence must never contain the blank id")
        return ids

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.itos[i] for i in ids if i != self.blank_index]

    def to_json(self) -> str:
        return json.dumps({"blank_token": self.blank_token, "blank_index": self.blank_index,
                           "itos": self.itos}, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Vocabulary":
        data = json.loads(text)
        vocab = cls(data["itos"][1:], data["blank_token"], data["blank_index"])
        if vocab.itos != data["itos"]:
            raise ValueError("Vocabulary file is not in canonical (sorted) order")
        return vocab


def ctc_min_input_length(target: Sequence) -> int:
    """Smallest number of time steps CTC needs to emit `target`.

    CTC must put a blank between two identical neighbouring labels, so the
    minimum is len(target) + number of adjacent repeats. PyTorch's CTCLoss
    returns inf (or nan with zero_infinity=False) if the input is shorter.
    """
    repeats = sum(1 for a, b in zip(target, target[1:]) if a == b)
    return len(target) + repeats


def gloss_table_by_sentence(rows: Iterable[Tuple[str, str]], cfg: GlossConfig) -> Dict[str, List[str]]:
    """Map normalized sentence key -> normalized gloss tokens."""
    table: Dict[str, List[str]] = {}
    for sentence, raw in rows:
        key = normalize_sentence_key(sentence)
        if key in table:
            raise ValueError(f"Duplicate sentence in gloss CSV: {sentence!r}")
        table[key] = normalize_gloss(raw, cfg)
    return table
