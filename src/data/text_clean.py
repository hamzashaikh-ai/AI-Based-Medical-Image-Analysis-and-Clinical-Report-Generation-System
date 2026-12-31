"""Conservative radiology-report cleaning that keeps negation and uncertainty intact (Week 03).

What the cleaning does
    - normalises odd characters (curly quotes, dashes, non-breaking spaces, control characters)
    - collapses repeated whitespace and newlines, fixes spacing around punctuation, turns a stray
      double full stop ("limits. .") into one
    - writes every anonymisation token ("XXXX", "XX", ...) as the single placeholder "XXXX"
    - removes a heading label that sits at the very start of a section ("IMPRESSION: ...")

What it deliberately does NOT do
    - no lower-casing, no stopword removal, no stemming or lemmatisation, no punctuation stripping
    Words such as "no", "not" and "without" are stopwords in ordinary NLP cleaning, but in a report
    they reverse the meaning ("no pleural effusion"). Commas and full stops mark where a negation
    stops applying ("No effusion, pneumothorax, or pneumonia."), so they stay too.

Every cleaned section can be checked against its raw text with `cue_mismatches`: the number of
negation and uncertainty cues must be identical before and after cleaning.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

import pandas as pd

# --------------------------------------------------------------------------- cleaning
_CHAR_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u00a0": " ",
})
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ANON = re.compile(r"(?<![A-Za-z])X{2,}(?![A-Za-z])")

HEADING_RE = re.compile(r"\b(findings?|impressions?|indications?|comparisons?|technique|history)\s*:", re.I)
_LEADING_HEADING_RE = re.compile(
    r"^\s*(?:findings?|impressions?|indications?|comparisons?|technique|history)\s*:\s*", re.I)


def clean_text(s) -> str:
    """Clean one report section. Missing values become an empty string."""
    if s is None or (isinstance(s, float) and s != s):
        return ""
    s = unicodedata.normalize("NFC", str(s)).translate(_CHAR_MAP)
    s = _CONTROL.sub("", s)
    s = _ANON.sub("XXXX", s)                          # one placeholder for every anonymised word
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(?<!\.)\. ?\.(?!\.)", ".", s)         # stray "limits. ." or "limits.." -> "limits." (a real "..." stays)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)            # no space before punctuation
    s = re.sub(r"(?<=[a-z])\.(?=[A-Z])", ". ", s)     # "normal.Heart" -> "normal. Heart"
    s = re.sub(r"([,;:])(?=[A-Za-z])", r"\1 ", s)     # "mild,stable" -> "mild, stable"
    return s


def strip_leading_heading(text: str):
    """Remove a heading label such as 'IMPRESSION:' at the very start. Returns (text, heading or None)."""
    m = _LEADING_HEADING_RE.match(text)
    if not m:
        return text, None
    return text[m.end():], m.group(0).strip().rstrip(":").strip().lower()


def clean_section(raw):
    """Clean one section. Returns (clean_text, leading_heading_removed, heading_found_inside)."""
    text = clean_text(raw)
    text, removed = strip_leading_heading(text)
    inside = bool(HEADING_RE.search(text))
    return text, removed, inside


# --------------------------------------------------------------------------- negation / uncertainty cues
_I = re.IGNORECASE
NEGATION_CUES = {
    "no": r"\bno\b", "not": r"\bnot\b", "without": r"\bwithout\b", "negative": r"\bnegative\b",
    "absent": r"\babsen(?:t|ce)\b", "free_of": r"\bfree of\b", "nor": r"\bnor\b",
    "neither": r"\bneither\b", "none": r"\bnone\b", "resolved": r"\bresolved\b",
    "ruled_out": r"\brul(?:e|ed) out\b", "cannot": r"\bcannot\b|\bcan not\b",
    "contraction": r"\b\w+n't\b",
}
UNCERTAINTY_CUES = {
    "possible": r"\bpossibl[ey]\b", "probable": r"\bprobabl[ey]\b", "likely": r"\b(?:un)?likely\b",
    "may": r"\bmay\b", "might": r"\bmight\b", "could": r"\bcould\b",
    "suggest": r"\bsuggest(?:s|ed|ive|ing)?\b", "suspect": r"\bsuspect(?:ed)?\b|\bsuspicious\b",
    "equivocal": r"\bquestionabl[ey]\b|\bequivocal\b|\bindeterminate\b|\buncertain\b",
    "cannot_exclude": r"\bcannot be (?:excluded|ruled out)\b|\bcannot (?:exclude|rule out)\b|\bnot excluded\b",
    "consistent_with": r"\bconsistent with\b|\bcompatible with\b",
    "concerning": r"\bconcern(?:ing)? for\b|\bconcerning\b",
    "versus": r"\bversus\b|\bvs\b",
    "perhaps": r"\bperhaps\b", "borderline": r"\bborderline\b",
    "question_mark": r"\?",
}
_CUES = {f"neg:{k}": re.compile(v, _I) for k, v in NEGATION_CUES.items()}
_CUES.update({f"unc:{k}": re.compile(v, _I) for k, v in UNCERTAINTY_CUES.items()})


def _for_counting(text) -> str:
    if text is None or (isinstance(text, float) and text != text):
        return ""
    return re.sub(r"\s+", " ", str(text).translate(_CHAR_MAP))   # newlines must not hide "cannot be excluded"


def count_cues(text) -> Counter:
    """How many times each negation ('neg:...') and uncertainty ('unc:...') cue occurs."""
    t = _for_counting(text)
    c = Counter()
    for name, rx in _CUES.items():
        n = len(rx.findall(t))
        if n:
            c[name] = n
    return c


def cue_totals(text):
    """(number of negation cues, number of uncertainty cues) in a text."""
    c = count_cues(text)
    return (sum(v for k, v in c.items() if k.startswith("neg:")),
            sum(v for k, v in c.items() if k.startswith("unc:")))


def cue_names(text, prefix: str) -> str:
    """Cue names found in a text, for example 'no;without' (prefix 'neg:' or 'unc:')."""
    return ";".join(sorted(k[len(prefix):] for k in count_cues(text) if k.startswith(prefix)))


def cue_mismatches(raw_series, clean_series) -> pd.DataFrame:
    """Rows where the cue counts of the raw and the cleaned text differ. An empty table means no cue was lost."""
    rows = []
    for i, (r, c) in enumerate(zip(raw_series, clean_series)):
        a, b = count_cues(r), count_cues(c)
        for k in set(a) | set(b):
            if a[k] != b[k]:
                rows.append({"row": i, "cue": k, "raw": a[k], "clean": b[k]})
    return pd.DataFrame(rows, columns=["row", "cue", "raw", "clean"])


# --------------------------------------------------------------------------- negative control
_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as",
    "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these", "those",
    "there", "here", "he", "she", "they", "we", "you", "i", "has", "have", "had", "do", "does", "did",
    "no", "nor", "not", "than", "too", "very", "can", "will", "just", "so", "if", "then", "into", "over",
}


def naive_clean(s) -> str:
    """What typical NLP cleaning does (lower-case, drop punctuation, drop stopwords).

    Used only as a negative control: it removes 'no' and 'not', so the cue check must flag it.
    """
    if s is None or (isinstance(s, float) and s != s):
        return ""
    s = re.sub(r"[^a-z\s]", " ", str(s).lower())
    return " ".join(w for w in s.split() if w not in _STOPWORDS)
