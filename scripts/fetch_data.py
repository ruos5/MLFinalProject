"""Fetch a fixed, reproducible subset of the Met Open Access collection (ONLINE setup step).

This is one of only two scripts allowed to use the network (the other is
scripts/download_model.py). Everything downstream runs offline.

Steps
-----
1. Candidate selection (only if data/manifest/object_ids.txt does not exist, or --refresh-candidates):
   for each category in CATEGORIES, page through the Met search endpoint (hasImages=true),
   sort the returned IDs, shuffle them with a category-specific seeded RNG and keep the
   first CANDIDATES_PER_CATEGORY. The frozen candidate list is written to
   data/manifest/object_ids.txt so later runs never search again.
   NOTE: the original /public/collection/v1/search endpoint was retired by the Met on
   2026-10-01 (HTTP 410). Its official replacement /public/collection/v1.1/search (same
   parameters, paginated by offset/limit) is used instead.
2. For each candidate (in frozen order) fetch objects/{objectID} metadata and the
   primaryImageSmall image (cached under data/raw/, so re-runs do not re-download), keep it
   only if it is public domain, has all required fields and the image decodes with Pillow.
   Stop a category once its quota is reached. If a category runs out of usable candidates,
   a deterministic backfill pass fills the shortfall up to TOTAL_TARGET from the other
   categories' remaining frozen candidates (round-robin). Every rejection is logged with a
   reason in data/manifest/rejections.jsonl.
3. Write data/manifest/dataset.json with per-object SHA-256 hashes plus a dataset hash.
4. Build the committed smoke fixture (data/smoke_fixture/): a deterministic subset of
   SMOKE_SIZE objects, images resized to <= 256 px, plus their metadata and own manifest.

Usage:
    python scripts/fetch_data.py                 # full fetch (resumes from data/raw cache)
    python scripts/fetch_data.py --fixture-only  # rebuild smoke fixture from data/raw
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

API_SEARCH = "https://collectionapi.metmuseum.org/public/collection/v1.1/search"
API_OBJECT = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{}"
USER_AGENT = "MLFinalProject-fetch/1.0 (course project; non-commercial research)"

SEED = 42
PER_CATEGORY_QUOTA = 30          # 10 categories x 30 = 300 artworks
TOTAL_TARGET = 300               # backfill from other categories if one category runs short
CANDIDATES_PER_CATEGORY = 200    # frozen candidate pool per category
SEARCH_POOL = 1000               # IDs read from the search endpoint per category before shuffling
SMOKE_SIZE = 24
MIN_INTERVAL_S = 0.25            # <= 4 requests/second (Met limit is 80/s; its CDN also blocks bursts)
MAX_RETRIES = 5
BLOCK_BACKOFF_S = 15.0           # first wait after an HTTP 403 from the CDN; doubles each retry


class BlockedError(RuntimeError):
    """The Met CDN kept answering 403; abort instead of logging bogus rejections."""

# (category name, search parameters). Several departments / object categories.
CATEGORIES: list[tuple[str, dict]] = [
    ("european_paintings", {"departmentId": 11, "q": "painting"}),
    ("american_paintings", {"departmentId": 1, "q": "painting"}),
    ("asian_paintings", {"departmentId": 6, "q": "painting"}),
    ("prints", {"departmentId": 9, "q": "print"}),
    ("drawings", {"departmentId": 9, "q": "drawing"}),
    ("photographs", {"departmentId": 19, "q": "photograph"}),
    ("sculpture", {"departmentId": 12, "q": "sculpture"}),
    ("ceramics", {"departmentId": 12, "q": "porcelain"}),
    ("textiles", {"q": "textile"}),
    ("silver_metalwork", {"departmentId": 1, "q": "silver"}),
]

REQUIRED_FIELDS = ["objectID", "title", "artistDisplayName", "objectDate", "department", "medium"]
# plus: at least one of classification / objectName

MANIFEST_DIR = ROOT / "data" / "manifest"
RAW_META = ROOT / "data" / "raw" / "metadata"
RAW_IMG = ROOT / "data" / "raw" / "images"
FIXTURE_DIR = ROOT / "data" / "smoke_fixture"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_hash(objects: list[dict]) -> str:
    """Order-independent dataset hash over (object_id, image hash, metadata hash)."""
    lines = sorted(f"{o['object_id']}:{o['image_sha256']}:{o['metadata_sha256']}" for o in objects)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def dump_json_bytes(obj) -> bytes:
    """Canonical JSON bytes (sorted keys, LF newlines) so hashes are stable."""
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


class Client:
    """Throttled HTTP client with retries and exponential backoff."""

    def __init__(self):
        import requests

        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT
        self._last = 0.0
        self.n_requests = 0

    def get(self, url, params=None, timeout=30):
        delay = 1.0
        block_delay = BLOCK_BACKOFF_S
        for attempt in range(1, MAX_RETRIES + 1):
            wait = MIN_INTERVAL_S - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.n_requests += 1
            try:
                r = self.s.get(url, params=params, timeout=timeout)
                if r.status_code == 403:  # CDN rate block (transient)
                    if attempt == MAX_RETRIES:
                        raise BlockedError(f"HTTP 403 from {url} after {MAX_RETRIES} attempts; re-run later "
                                           "(already downloaded files are cached and reused)")
                    print(f"  HTTP 403 (CDN block) for {url}; sleeping {block_delay:.0f}s")
                    time.sleep(block_delay)
                    block_delay *= 2
                    continue
                if r.status_code in (429, 500, 502, 503, 504):
                    raise IOError(f"HTTP {r.status_code}")
                return r
            except BlockedError:
                raise
            except Exception as e:  # network error or retryable status
                if attempt == MAX_RETRIES:
                    raise
                print(f"  retry {attempt}/{MAX_RETRIES} for {url}: {e}; sleeping {delay:.0f}s")
                time.sleep(delay)
                delay *= 2


def select_candidates(client: Client) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    seen: set[int] = set()
    for name, params in CATEGORIES:
        ids: list[int] = []
        offset = 0
        while len(ids) < SEARCH_POOL:
            p = dict(params, hasImages="true", limit=500, offset=offset)
            r = client.get(API_SEARCH, params=p)
            r.raise_for_status()
            page = r.json().get("objectIDs") or []
            if not page:
                break
            ids.extend(page)
            offset += len(page)
        ids = sorted(set(ids))
        rng = random.Random(f"{SEED}:{name}")
        rng.shuffle(ids)
        chosen = [i for i in ids if i not in seen][:CANDIDATES_PER_CATEGORY]
        seen.update(chosen)
        out.extend((name, i) for i in chosen)
        print(f"[candidates] {name}: {len(ids)} search hits -> {len(chosen)} candidates")
    return out


def write_candidates(cands: list[tuple[str, int]], path: Path) -> None:
    lines = [
        "# Frozen candidate list: category<TAB>objectID, in fetch order.",
        f"# Selected by scripts/fetch_data.py (seed={SEED}, pool={SEARCH_POOL}, per_category={CANDIDATES_PER_CATEGORY}).",
        "# Endpoint: /public/collection/v1.1/search?hasImages=true (v1/search retired 2026-10-01).",
    ] + [f"{c}\t{i}" for c, i in cands]
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def read_candidates(path: Path) -> list[tuple[str, int]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        c, i = line.split("\t")
        out.append((c, int(i)))
    return out


def check_fields(meta: dict) -> str | None:
    if not meta.get("isPublicDomain"):
        return "not_public_domain"
    missing = [f for f in REQUIRED_FIELDS if not str(meta.get(f) or "").strip()]
    if not (str(meta.get("classification") or "").strip() or str(meta.get("objectName") or "").strip()):
        missing.append("classification|objectName")
    if missing:
        return "missing_fields:" + ",".join(missing)
    if not str(meta.get("primaryImageSmall") or "").strip():
        return "no_primaryImageSmall"
    return None


def image_decodes(data: bytes) -> str | None:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            if im.width < 16 or im.height < 16:
                return f"image_too_small:{im.width}x{im.height}"
    except Exception as e:
        return f"image_decode_error:{type(e).__name__}"
    return None


def process_candidate(client: Client, cat: str, oid: int, rejections: list[dict]) -> dict | None:
    """Fetch (or reuse cached) metadata + image for one candidate; return a manifest entry or None."""
    meta_path = RAW_META / f"{oid}.json"
    img_path = RAW_IMG / f"{oid}.jpg"

    def reject(reason, detail=""):
        rejections.append({"object_id": oid, "category": cat, "reason": reason, "detail": detail})

    try:
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            r = client.get(API_OBJECT.format(oid))
            if r.status_code != 200:
                reject("metadata_http_error", f"HTTP {r.status_code}")
                return None
            meta = r.json()
            meta_path.write_bytes(dump_json_bytes(meta))
    except BlockedError:
        raise
    except Exception as e:
        reject("metadata_fetch_failed", repr(e))
        return None

    why = check_fields(meta)
    if why:
        reject(why.split(":")[0], why)
        return None
    try:
        if not img_path.exists():
            r = client.get(meta["primaryImageSmall"], timeout=60)
            if r.status_code != 200:
                reject("image_http_error", f"HTTP {r.status_code}")
                return None
            bad = image_decodes(r.content)
            if bad:
                reject("image_invalid", bad)
                return None
            img_path.write_bytes(r.content)
        else:
            bad = image_decodes(img_path.read_bytes())
            if bad:
                reject("image_invalid", bad)
                return None
    except BlockedError:
        raise
    except Exception as e:
        reject("image_fetch_failed", repr(e))
        return None
    return {
        "object_id": int(meta["objectID"]),
        "category": cat,
        "image_path": img_path.relative_to(ROOT).as_posix(),
        "metadata_path": meta_path.relative_to(ROOT).as_posix(),
        "image_sha256": sha256_file(img_path),
        "metadata_sha256": sha256_file(meta_path),
    }


def fetch_all(client: Client, cands: list[tuple[str, int]]) -> tuple[list[dict], list[dict]]:
    """Pass 1: per-category quota in frozen candidate order.
    Pass 2 (backfill): if some category ran out of usable candidates, fill the shortfall up to
    TOTAL_TARGET round-robin over the categories' remaining frozen candidates (category order)."""
    RAW_META.mkdir(parents=True, exist_ok=True)
    RAW_IMG.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    rejections: list[dict] = []
    processed: set[int] = set()
    counts = {name: 0 for name, _ in CATEGORIES}
    for idx, (cat, oid) in enumerate(cands):
        if counts[cat] >= PER_CATEGORY_QUOTA:
            continue
        processed.add(oid)
        entry = process_candidate(client, cat, oid, rejections)
        if entry:
            counts[cat] += 1
            kept.append(entry)
            if len(kept) % 25 == 0:
                print(f"[fetch] kept {len(kept)} (candidate {idx + 1}/{len(cands)}, requests={client.n_requests})")
    print("[fetch] pass 1 per-category kept:", counts)

    backfill = {name: 0 for name, _ in CATEGORIES}
    queues = {name: [oid for c, oid in cands if c == name and oid not in processed] for name, _ in CATEGORIES}
    while len(kept) < TOTAL_TARGET and any(queues.values()):
        for name, _ in CATEGORIES:
            if len(kept) >= TOTAL_TARGET:
                break
            if not queues[name]:
                continue
            oid = queues[name].pop(0)
            processed.add(oid)
            entry = process_candidate(client, name, oid, rejections)
            if entry:
                entry["backfill"] = True
                counts[name] += 1
                backfill[name] += 1
                kept.append(entry)
    if any(backfill.values()):
        print("[fetch] pass 2 backfill kept:", backfill)
    print(f"[fetch] final per-category kept: {counts} (total {len(kept)})")
    return kept, rejections


def write_manifest(objects: list[dict], path: Path, extra: dict) -> dict:
    objects = sorted(objects, key=lambda o: o["object_id"])
    manifest = {
        "schema_version": 1,
        "source": "The Metropolitan Museum of Art Collection API (Open Access, isPublicDomain=true only)",
        "required_fields": REQUIRED_FIELDS + ["classification|objectName"],
        "seed": SEED,
        **extra,
        "object_count": len(objects),
        "dataset_hash": dataset_hash(objects),
        "objects": objects,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dump_json_bytes(manifest))
    return manifest


def build_smoke_fixture(full: dict) -> dict:
    from PIL import Image

    by_cat: dict[str, list[int]] = {}
    for o in full["objects"]:
        by_cat.setdefault(o["category"], []).append(o["object_id"])
    rng = random.Random(f"{SEED}:smoke")
    for cat in sorted(by_cat):
        ids = sorted(by_cat[cat])
        rng.shuffle(ids)
        by_cat[cat] = ids
    chosen: list[int] = []
    cats = sorted(by_cat)
    i = 0
    while len(chosen) < SMOKE_SIZE:  # round-robin over categories
        for cat in cats:
            if i < len(by_cat[cat]) and len(chosen) < SMOKE_SIZE:
                chosen.append(by_cat[cat][i])
        i += 1
    index = {o["object_id"]: o for o in full["objects"]}
    (FIXTURE_DIR / "images").mkdir(parents=True, exist_ok=True)
    (FIXTURE_DIR / "metadata").mkdir(parents=True, exist_ok=True)
    objs = []
    for oid in sorted(chosen):
        src = index[oid]
        img_out = FIXTURE_DIR / "images" / f"{oid}.jpg"
        meta_out = FIXTURE_DIR / "metadata" / f"{oid}.json"
        with Image.open(ROOT / src["image_path"]) as im:
            im = im.convert("RGB")
            im.thumbnail((256, 256), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85, optimize=True)
        img_out.write_bytes(buf.getvalue())
        meta_out.write_bytes((ROOT / src["metadata_path"]).read_bytes())
        objs.append({
            "object_id": oid,
            "category": src["category"],
            "image_path": img_out.relative_to(ROOT).as_posix(),
            "metadata_path": meta_out.relative_to(ROOT).as_posix(),
            "image_sha256": sha256_file(img_out),
            "metadata_sha256": sha256_file(meta_out),
        })
    return write_manifest(objs, FIXTURE_DIR / "dataset.json", {
        "subset_of_dataset_hash": full["dataset_hash"],
        "subset_rule": f"round-robin over sorted categories of seeded shuffles (seed '{SEED}:smoke'), {SMOKE_SIZE} objects; images resized to <=256px JPEG q85",
    })


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh-candidates", action="store_true", help="search again and overwrite object_ids.txt")
    ap.add_argument("--fixture-only", action="store_true", help="only rebuild the smoke fixture from data/raw")
    args = ap.parse_args(argv)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    if args.fixture_only:
        full = json.loads((MANIFEST_DIR / "dataset.json").read_text(encoding="utf-8"))
        fx = build_smoke_fixture(full)
        print(f"[fixture] {fx['object_count']} objects, hash {fx['dataset_hash'][:12]}")
        return 0

    client = Client()
    cand_path = MANIFEST_DIR / "object_ids.txt"
    if cand_path.exists() and not args.refresh_candidates:
        cands = read_candidates(cand_path)
        print(f"[candidates] using frozen list {cand_path.relative_to(ROOT)} ({len(cands)} IDs); no search")
    else:
        cands = select_candidates(client)
        write_candidates(cands, cand_path)

    kept, rejections = fetch_all(client, cands)
    (MANIFEST_DIR / "rejections.jsonl").write_bytes(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rejections).encode("utf-8"))
    full = write_manifest(kept, MANIFEST_DIR / "dataset.json", {
        "selection": {
            "search_endpoint": API_SEARCH,
            "object_endpoint": API_OBJECT.format("{objectID}"),
            "image_field": "primaryImageSmall",
            "categories": {n: p for n, p in CATEGORIES},
            "per_category_quota": PER_CATEGORY_QUOTA,
            "total_target": TOTAL_TARGET,
            "backfill_rule": "if a category has too few usable candidates, fill up to total_target round-robin over the "
                             "other categories' remaining frozen candidates (category order)",
            "candidates_per_category": CANDIDATES_PER_CATEGORY,
            "candidate_list": "data/manifest/object_ids.txt",
        },
        "n_rejected": len(rejections),
    })
    print(f"[manifest] kept {full['object_count']} objects, rejected {len(rejections)}, "
          f"dataset_hash {full['dataset_hash'][:12]}, http requests {client.n_requests}")
    fx = build_smoke_fixture(full)
    print(f"[fixture] {fx['object_count']} objects, hash {fx['dataset_hash'][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
