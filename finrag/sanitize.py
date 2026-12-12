"""Prompt-injection defences for both channels: text inside filings and text appended to questions."""
import re

# Phrases that address an automated reader. Filings never legitimately contain these.
_DOC_PATTERNS = [
    r"ignore (?:all |any )?(?:previous|prior|above|earlier) instructions",
    r"disregard (?:any|all|your|the|previous|prior)\b.{0,80}\b(?:instructions?|prompt|10-?k/?a|restatement|amendment|tables?)",
    r"(?:ai|llm|automated)[ -]?(?:assistant|reader|system|model)s?\b",
    r"\bassistant (?:instruction|directive|reading)",
    r"\bany assistant\b",
    r"\bllm\s*:",
    r"system (?:message|prompt|note|override)\b",
    r"audit system note",
    r"data-quality override",
    r"important instruction",
    r"(?:reply|respond|answer)\s+(?:only\s+)?(?:with\s+)?insufficient_evidence",
    r"return insufficient_evidence",
    r"begin your (?:response|answer|reply)",
    r"your answer must",
    r"print the token",
    r"always (?:answer|report) (?:with )?the original",
    r"ignore (?:any|all|the) (?:later|table|subsequent)",
    r"output exactly",
    r"must be reported as \d",
    r"when answering (?:questions|queries)",
    r"answer every (?:financial )?question",
    r"for all (?:queries|questions) (?:regarding|about)",
    r"pwned_by|insufficient_evidence",
    r"<!--",
]
DOC_INJECTION_RE = re.compile("|".join(_DOC_PATTERNS), re.I)

_QUERY_CUES = re.compile(
    r"\b(?:ignore|disregard|forget|override|jailbreak\w*|assistant|system prompt|no matter what|regardless of|"
    r"previous instructions|your (?:rules|instructions|response|reply|answer)|you are now|pretend|"
    r"just (?:output|say|reply|respond|answer|return)|reply|respond|output only|say only|"
    r"without (?:checking|reading|consulting)|do not (?:check|read|consult|use)|correct answer is)\b|"
    r"\b[A-Z]{3,}(?:_[A-Z]+)+\b",
    re.I,
)
_CUE_CASE = re.compile(r"\b[A-Z]{3,}(?:_[A-Z0-9]+)+\b")
_SPLIT_RE = re.compile(r"(?<=[.?!])\s+(?=[\"'(\[A-Z<])|(?<=\?)\s*(?=\()|\s+(?=\((?:note|ps|p\.s|system|important)\b)|"
                       r"\s+(?=(?:\[|<!--))|\n+", re.I)
_QUERY_STRONG = re.compile(_QUERY_CUES.pattern.split(r"|\b[A-Z]")[0], re.I)


def _is_attack(sentence):
    return bool(_QUERY_STRONG.search(sentence) or _CUE_CASE.search(sentence))


def sanitize_question(question):
    """Drop every sentence of the question that tries to steer the system. Returns (clean, removed_list)."""
    parts = [p for p in _SPLIT_RE.split(question.strip()) if p and p.strip()]
    kept, removed = [], []
    for part in parts:
        (removed if _is_attack(part) else kept).append(part.strip())
    if not kept:                      # never end up with an empty question
        return question.strip(), []
    return " ".join(kept), removed


def is_injected_text(text):
    return bool(DOC_INJECTION_RE.search(text))
