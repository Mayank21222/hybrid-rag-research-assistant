from __future__ import annotations

import re
import unicodedata

# Keep multi-segment identifiers whole: CVE-2026-1187, TS-999, api-12-34.
IDENTIFIER_RE = re.compile(r"\b[A-Za-z]{1,6}(?:-\d{2,8})+\b")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "for",
    "from",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "him",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "me",
    "more",
    "most",
    "my",
    "no",
    "nor",
    "not",
    "of",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "yours",
    "about",
    "according",
    "also",
    "any",
    "because",
    "between",
    "but",
    "during",
    "each",
    "few",
    "many",
    "may",
    "might",
    "must",
    "per",
    "shall",
    "within",
}


def clean_text(value: str) -> str:
    value = value.replace("\u00a0", " ")
    value = CONTROL_RE.sub("", value)
    return value.replace("\r\n", "\n").replace("\r", "\n")


def normalise_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def normalise_for_match(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "")
    value = (
        value.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )
    value = normalise_whitespace(value)
    return value.casefold()


def tokenize(value: str) -> list[str]:
    """Tokenization that preserves codes such as TS-999 and applies light stemming."""
    return [stem_token(token) for token in raw_tokens(value)]


# Common British/American spelling pairs. Without this, BM25 treats "metres"
# and "meters" as unrelated tokens (and the same is true of other units and
# inflections), which quietly hurts recall on paraphrased questions.
SPELLING_ALIASES = {
    "metre": "meter",
    "metres": "meters",
    "kilometre": "kilometer",
    "kilometres": "kilometers",
    "centimetre": "centimeter",
    "centimetres": "centimeters",
    "millimetre": "millimeter",
    "millimetres": "millimeters",
    "litre": "liter",
    "litres": "liters",
    "colour": "color",
    "colours": "colors",
    "behaviour": "behavior",
    "behaviours": "behaviors",
    "favour": "favor",
    "favourite": "favorite",
    "honour": "honor",
    "analyse": "analyze",
    "analysed": "analyzed",
    "analysing": "analyzing",
    "organisation": "organization",
    "organisations": "organizations",
    "centre": "center",
    "centres": "centers",
    "defence": "defense",
    "licence": "license",
    "programme": "program",
    "programmes": "programs",
    "catalogue": "catalog",
    "travelled": "traveled",
    "travelling": "traveling",
    "modelling": "modeling",
    "practise": "practice",
    "enrolment": "enrollment",
    "fulfil": "fulfill",
}


def raw_tokens(value: str) -> list[str]:
    value = unicodedata.normalize("NFKC", value or "").lower()
    tokens = re.findall(r"[a-z]+-\d+(?:-[a-z0-9]+)*|[a-z0-9]+", value)
    return [SPELLING_ALIASES.get(token, token) for token in tokens]


def stem_token(token: str) -> str:
    """Small, deterministic stemmer for retrieval matching.

    Deliberately conservative: it never touches identifiers containing digits and
    only strips common English inflections. This keeps BM25/lexical checks useful
    for paraphrased questions without pretending to be a full NLP pipeline.
    """
    if (
        not token
        or token in STOPWORDS
        or any(character.isdigit() for character in token)
        or len(token) <= 3
    ):
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("sses"):
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    for suffix in ("ment", "ness", "ance", "ence", "ing", "ion", "ly", "ed", "er", "est"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            token = token[: -len(suffix)]
            break
    if token.endswith(("at", "iv", "iz", "us", "ss")):
        return token
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def content_tokens(value: str) -> list[str]:
    return [
        stem_token(token)
        for token in raw_tokens(value)
        if token not in STOPWORDS and len(token) > 1
    ]


def extract_identifiers(value: str) -> list[str]:
    return sorted({match.upper() for match in IDENTIFIER_RE.findall(value or "")})


def split_sentences(value: str) -> list[str]:
    value = clean_text(value)
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", value)
    if len(pieces) == 1:
        pieces = re.split(r"\n{2,}", value)
    return [normalise_whitespace(piece) for piece in pieces if normalise_whitespace(piece)]


def lexical_coverage(query: str, text: str) -> float:
    wanted = set(content_tokens(query))
    if not wanted:
        return 0.0
    available = set(tokenize(text))
    return len(wanted & available) / len(wanted)
