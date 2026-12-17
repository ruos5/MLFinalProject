"""Automatic object-type condition for a query (deterministic, offline, no model).

A query such as "a Chinese hanging scroll of mountains" names the kind of object it wants. CLIP
can rank a woodblock print of mountains just as high, and no other check looks at the object type.
This module derives a condition from the query text alone, using only words that the collection's
own museum records use for object types:

  1. Vocabulary. Two lists are read from the records of the frozen dataset. Type terms are the
     first classification segment ("Sculpture-Bronze" -> sculpture) and the object names
     ("Hanging scroll", "Teapot"). Qualifier terms are the later classification segments (bronze)
     and the leading phrase of the medium with its last word ("Woodblock print; ink and color on
     paper" -> woodblock print, print). A term is kept only if at least `min_records` records carry
     it, and a qualifier that is also a type term counts as a type term.
  2. Detection. Only the head of the query is scanned, i.e. the words before the first preposition,
     so "a still life with flowers in a vase" does not ask for a vase. Type terms are matched first,
     then qualifiers, longest first within each list. A term that lies inside an earlier hit is
     dropped. "a woodblock print page" therefore yields print (type) and woodblock print (qualifier).
  3. Condition. `object_type_any: [terms]` holds for a record when its classification, object name
     or medium contains at least one of the terms. "Any" is deliberate: record wording varies
     (a photograph may be catalogued as "albumen silver print"), and this variant was the only one
     of three that blocked no relevant result on the validation queries.

Nothing here is written per query, and nothing is read from labels or from test results at run time.
"""
from __future__ import annotations

import re
from collections import Counter

PREPOSITIONS = {"of", "with", "in", "on", "by", "from", "into", "at", "over"}
CRITERION = "object_type_any"
TYPE_FIELDS = ("classification", "objectName", "medium")


def _singular(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _words(s: str | None) -> list[str]:
    return [_singular(w) for w in re.findall(r"[a-z]+", (s or "").lower())]


def _head(s: str | None, stop: set[str]) -> list[str]:
    """Normalised words before the first stop word."""
    out: list[str] = []
    for w in re.findall(r"[a-z]+", (s or "").lower()):
        if w in stop:
            break
        out.append(_singular(w))
    return out


def record_terms(meta: dict | None) -> tuple[set[str], set[str]]:
    """(type terms, qualifier terms) that one metadata record carries."""
    types: set[str] = set()
    quals: set[str] = set()
    if not meta:
        return types, quals
    segs = [" ".join(_words(x)) for x in re.split(r"-", str(meta.get("classification") or ""))]
    segs = [x for x in segs if x]
    if segs:
        types.add(segs[0])
        quals.update(segs[1:])
    for part in re.split(r"[;,]", str(meta.get("objectName") or "")):
        w = _words(part)
        if 1 <= len(w) <= 2:
            types.add(" ".join(w))
    lead = _head(re.split(r"[;,]", str(meta.get("medium") or ""))[0], PREPOSITIONS | {"and"})
    if 1 <= len(lead) <= 3:
        quals.add(" ".join(lead))
        quals.add(lead[-1])
    return types, quals


def build_vocabulary(dataset, min_records: int = 2) -> dict:
    """{"types": [...], "qualifiers": [...]}: sorted terms carried by at least `min_records` records."""
    t_count: Counter = Counter()
    q_count: Counter = Counter()
    for oid in dataset.object_ids:
        t, q = record_terms(dataset.load_metadata(oid))
        t_count.update(t)
        q_count.update(q)
    types = {t for t, n in t_count.items() if n >= min_records}
    quals = {t for t, n in q_count.items() if n >= min_records} - types
    return {"types": sorted(types), "qualifiers": sorted(quals)}


def detect_terms(text: str, vocabulary: dict) -> list[str]:
    """Vocabulary terms in the head of the query: type terms first, then qualifiers, longest first."""
    head = _head(text, PREPOSITIONS)
    found: list[str] = []
    for terms in (set(vocabulary.get("types", [])), set(vocabulary.get("qualifiers", []))):
        for n in (3, 2, 1):
            for i in range(len(head) - n + 1):
                gram = " ".join(head[i:i + n])
                if gram in terms and not any(gram in f for f in found):
                    found.append(gram)
    return found


def record_matches(meta: dict, terms) -> tuple[str, str]:
    """(status, message) for the `object_type_any` criterion against one metadata record."""
    words = _words(" ".join(str(meta.get(f) or "") for f in TYPE_FIELDS))
    if not words:
        return "unknown", "object type: classification, objectName and medium are all missing"
    spaced, joined = " ".join(words), "".join(words)
    hits = [t for t in terms if (t in spaced if " " in t else t in joined)]
    shown = [str(meta.get(f) or "").strip() for f in TYPE_FIELDS]
    return ("pass" if hits else "fail"), f"object type: want any of {list(terms)} in {shown}"


def add_object_type_criteria(queries: list[dict], dataset, min_records: int = 2) -> tuple[list[dict], dict]:
    """Copy the queries, adding `object_type_any` where the query head names a known object type."""
    vocab = build_vocabulary(dataset, min_records)
    out, derived = [], {}
    for q in queries:
        terms = detect_terms(q.get("text", ""), vocab)
        if terms:
            q = dict(q, required_criteria={**(q.get("required_criteria") or {}), CRITERION: terms})
            derived[q["query_id"]] = terms
        out.append(q)
    info = {"enabled": True, "criterion": CRITERION, "min_records": int(min_records),
            "vocabulary_size": len(vocab["types"]) + len(vocab["qualifiers"]), "vocabulary": vocab, "n_queries_with_condition": len(derived), "conditions": derived}
    return out, info
