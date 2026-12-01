"""Write data/queries/queries.jsonl (offline).

The query texts below are hand-written natural-language descriptions. Splits are fixed by a
seeded shuffle: 15 val / 25 test. Adversarial queries are always placed in test so the val-only
threshold calibration never sees them.

Adversarial queries: the visual description matches a specific artwork, but a stated metadata
constraint contradicts that artwork's record (so CLIP gives a misleadingly high similarity score
while OBL_CRITERIA must fail).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_VAL = 15

QUERIES = [
    ("a portrait of a man in a dark coat with a white collar", {"classification": "Painting"}),
    ("a portrait painting of a woman in an elegant dress", {"classification": "Painting"}),
    ("ballet dancers in pink and green costumes", None),
    ("a bronze sculpture of a dancing woman", {"medium_contains": "Bronze"}),
    ("a stormy sea with a waterspout over the ocean", None),
    ("a mountain landscape with a lake", None),
    ("a Chinese hanging scroll of mountains and streams painted in ink", {"culture_contains": "China"}),
    ("a Japanese painting of a tiger", {"culture_contains": "Japan"}),
    ("cherry blossoms in bloom", None),
    ("a porcelain figurine of a dancing couple", {"classification": "Ceramics"}),
    ("a porcelain cup and saucer with painted decoration", {"classification": "Ceramics"}),
    ("a silver teapot", {"medium_contains": "Silver"}),
    ("silver spoons", None),
    ("a sugar bowl with a lid", None),
    ("a design drawing of chairs and furniture", {"artist_contains": "Chippendale"}),
    ("an architectural drawing of a building facade", {"classification": "Drawings"}),
    ("a black and white photograph of a rocky canyon", {"classification": "Photographs"}),
    ("a photograph of a waterfall in a forest", None),
    ("a studio portrait photograph of a standing person", {"classification": "Photographs", "date_before": 1900}),
    ("an old photograph of ancient ruins and columns", None),
    ("a marble bust of a man", {"classification": "Sculpture"}),
    ("a marble portrait bust of a young girl", None),
    ("a terracotta sculpture of a woman holding fruit", None),
    ("a winged angel carved in wood", None),
    ("a figure of a horse galloping", None),
    ("a hound dog painted in oil", {"date_before": 1900}),
    ("a still life with flowers in a vase", None),
    ("a still life of fruit", None),
    ("the dead Christ mourned by grieving figures", {"date_before": 1700}),
    ("an engraving of a saint holding a book", {"classification": "Prints"}),
    ("an etching of a street vendor selling goods", {"classification": "Prints"}),
    ("a woven silk textile with a floral pattern", {"classification": "Textiles"}),
    ("a ship sailing into a harbor", None),
    ("a winter street scene with snow", None),
    ("lions in a rocky landscape", None),
    ("a moonlit castle at night", None),
    ("a portrait of George Washington", None),
    ("a woodblock print page of bamboo and flowers from a Chinese painting manual", {"culture_contains": "China", "classification": "Prints"}),
    ("a dying stag lying on the ground", None),
]
ADVERSARIAL = [
    # Visually matches Degas, "Dancers, Pink and Green" (1885-95) but the date constraint contradicts the record.
    ("ballet dancers in pink and green tutus, painted before 1800", {"date_before": 1800}),
    # Visually matches the Degas bronze dancers, but the artist constraint contradicts the record.
    ("a bronze sculpture of a dancing woman by Auguste Rodin", {"artist_contains": "Rodin"}),
]


def main() -> int:
    rows = []
    for i, (text, crit) in enumerate(QUERIES, start=1):
        rows.append({"query_id": f"q{i:02d}", "text": text, **({"required_criteria": crit} if crit else {})})
    ids = [r["query_id"] for r in rows]
    rng = random.Random(SEED)
    shuffled = sorted(ids)
    rng.shuffle(shuffled)
    val = set(shuffled[:N_VAL])
    for r in rows:
        r["split"] = "val" if r["query_id"] in val else "test"
    for j, (text, crit) in enumerate(ADVERSARIAL, start=1):
        rows.append({"query_id": f"adv{j:02d}", "text": text, "required_criteria": crit, "adversarial": True, "split": "test"})
    out = ROOT / "data" / "queries" / "queries.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8"))
    n_val = sum(r["split"] == "val" for r in rows)
    print(f"wrote {out.relative_to(ROOT)}: {len(rows)} queries ({n_val} val, {len(rows) - n_val} test, {len(ADVERSARIAL)} adversarial)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
