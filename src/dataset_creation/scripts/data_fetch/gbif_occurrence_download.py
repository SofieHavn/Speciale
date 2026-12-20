#!/usr/bin/env python3
"""Provided by co-supervisor """
"""Resolve a species list against the GBIF backbone and download the occurrences.

password = 32JjN!CzkyZ8a2Q

Standalone script — does not import anything from this repository. It is the
extracted equivalent of the pipeline's ``resolve_keys`` + ``gbif_download``
ingest stages, talking to the GBIF REST API directly (only ``requests`` needed).

Steps:
  1. Read the species list (one scientific name per line).
  2. Resolve every name via the GBIF name-matching service
     (GET https://api.gbif.org/v2/species/match) to backbone taxon keys.
     Trailing "sp./spp." is stripped; EXACT/FUZZY/VARIANT matches at
     SPECIES/SUBSPECIES/VARIETY/GENUS/FAMILY/ORDER are accepted, and a
     HIGHERRANK match is expanded to its exact species-level alternatives
     (falling back to the higher-rank key itself, e.g. the genus).
     Results are cached in <out_dir>/.gbif_species_keys.json so a re-run is free.
  3. Build an occurrence-download predicate (taxon keys + basis of record +
     StillImage + source datasets), submit it with basic auth, poll until the
     job succeeds, fetch the zip into <out_dir>/ and extract it next to it.

GBIF has no dry-run endpoint for predicate downloads
(``POST /occurrence/download/request/validate`` answers
"Validation of predicate downloads not implemented"), so ``--dry-run`` instead
queries ``POST /occurrence/search/predicate`` for the number of matching
records and prints the exact payload and curl command that would be submitted.

Usage:
    python gbif_download.py <species_file> --user USER --password PWD [options]

    species_file  Text file with one scientific name per line
                  (blank lines ignored, duplicates dropped, order preserved).

Options:
    --user / --password   GBIF account (fall back to GBIF_USER / GBIF_PWD env vars)
    --email EMAIL         Notification address (default GBIF_EMAIL; none → no email)
    --out-dir DIR         Output directory (default ./dataset)
    --dataset-key KEY     Restrict to these GBIF dataset keys (repeatable;
                          default PlantNet, iNaturalist research-grade, Arter.dk)
    --no-dataset-filter   Drop the DATASET_KEY clause entirely
    --basis-of-record X   Default HUMAN_OBSERVATION; --any-basis drops the clause
    --format FMT          DWCA (default) or SIMPLE_CSV
    --poll-interval SEC   Seconds between status polls (default 60)
    --resume KEY          Skip submission; poll/fetch an existing download key
    --dry-run             Resolve names, report the record count, print the
                          request — but do not submit anything
    -v                    Debug logging

Example:
    python gbif_download.py src/ingest/ahdb-species.txt --user me --password '...' --dry-run
    python gbif_download.py src/ingest/ahdb-species.txt --user me --password '...'
    # -> ./dataset/taxon_keys.json
    #    ./dataset/resolved_names.tsv
    #    ./dataset/<download_key>.zip
    #    ./dataset/<download_key>/occurrence.txt, multimedia.txt, meta.xml, ...
"""

import argparse
import json
import logging
import os
import re
import shlex
import sys
import time
import zipfile
from pathlib import Path

import requests
from requests.auth import HTTPBasicAuth

log = logging.getLogger("gbif_download")

API_V1 = "https://api.gbif.org/v1"
API_V2 = "https://api.gbif.org/v2"

MATCH_URL = f"{API_V2}/species/match"
DOWNLOAD_REQUEST_URL = f"{API_V1}/occurrence/download/request"
DOWNLOAD_META_URL = f"{API_V1}/occurrence/download"
PREDICATE_SEARCH_URL = f"{API_V1}/occurrence/search/predicate"

DEFAULT_DATASET_KEYS = [
    "7a3679ef-5582-4aaa-81f0-8c2545cafc81",  # Pl@ntNet observations
    "50c9509d-22c7-4a22-a47d-8c48425ef4a7",  # iNaturalist research-grade
    "963a6b96-4d22-4428-86e4-afee52cf4a8e",  # Arter.dk
]

# Acceptance rules follow the EPPO-era normalisation in scripts/build_arable_pest_list.py:
# SUBSPECIES/VARIETY because many crop/pest prefnames are that granular
# ("Triticum aestivum subsp. aestivum"), and VARIANT because GBIF returns it for
# legitimate spelling variants at high confidence ("Chilocorus nigrita" → "C. nigritus").
_ACCEPTED_RANKS = {"SPECIES", "SUBSPECIES", "VARIETY", "GENUS", "FAMILY", "ORDER"}
_DIRECT_MATCH_TYPES = {"EXACT", "FUZZY", "VARIANT"}
_CACHE_CHECKPOINT_EVERY = 100
_MATCH_SLEEP = 0.05  # seconds between name-matching calls
_CHUNK = 1 << 20  # 1 MiB download chunks

_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = "gbif"


# ---------------------------------------------------------------------------
# Species list + name resolution
# ---------------------------------------------------------------------------


def read_species_list(path: Path) -> list[str]:
    if not path.exists():
        sys.exit(f"Species file not found: {path}")
    names = [n.strip() for n in path.read_text().splitlines() if n.strip()]
    return list(dict.fromkeys(names))  # deduplicate, preserve order


def _load_cache(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            log.warning("Cache file %s is corrupt — starting fresh", path)
    return {}


def _save_cache(cache: dict, path: Path) -> None:
    path.write_text(json.dumps(cache, indent=2))


def _strip_spp(name: str) -> str:
    stripped = re.sub(r"\s+sp{1,2}\.?$", "", name.strip())
    return stripped or name.strip()


def _usage_entry(usage: dict, match_type: str, rank: str) -> dict | None:
    key = usage.get("key")
    sci = usage.get("name") or usage.get("canonicalName") or usage.get("scientificName")
    return {"key": key, "scientificName": sci, "matchType": match_type, "rank": rank} if key else None


def _extract_accepted_entry(alt: dict) -> dict | None:
    usage = alt.get("usage", {})
    if usage.get("rank") != "SPECIES":
        return None
    src = alt.get("acceptedUsage", {}) if alt.get("synonym") else usage
    return _usage_entry(src, "EXACT", "SPECIES")


def _match_name(name: str) -> dict:
    r = _SESSION.get(
        MATCH_URL,
        params={"scientificName": _strip_spp(name), 
                "kingdom": "Plantae", # edited here
                "strict": "false", 
                "verbose": "true"}, 
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def resolve_name(name: str) -> list[dict] | None:
    """Query the GBIF name-matching service for one name.

    Returns a list of ``{key, scientificName, matchType, rank}`` matches, or
    None if the name could not be resolved to an accepted rank.
    """
    result = _match_name(name)
    usage = result.get("usage", {})
    diag = result.get("diagnostics", {})
    match_type = diag.get("matchType", "NONE")
    rank = usage.get("rank", "")

    if match_type in _DIRECT_MATCH_TYPES and rank in _ACCEPTED_RANKS:
        entry = _usage_entry(usage, match_type, rank)
        return [entry] if entry else None

    if match_type == "HIGHERRANK":
        # e.g. "Sonchus spp." → collect every exact species-level alternative
        entries: list[dict] = []
        seen: set = set()
        for alt in diag.get("alternatives", []):
            if alt.get("diagnostics", {}).get("matchType") == "EXACT":
                entry = _extract_accepted_entry(alt)
                if entry and entry["key"] not in seen:
                    entries.append(entry)
                    seen.add(entry["key"])
        if entries:
            return entries
        if rank in _ACCEPTED_RANKS:
            entry = _usage_entry(usage, "HIGHERRANK", rank)
            return [entry] if entry else None

    return None


def resolve_keys(names: list[str], out_dir: Path) -> list[str]:
    """Resolve *names* to unique GBIF taxon keys, caching per-name results.

    Writes <out_dir>/.gbif_species_keys.json (cache), taxon_keys.json and
    resolved_names.tsv. Returns the list of unique taxon key strings.
    """
    cache_path = out_dir / ".gbif_species_keys.json"
    keys_path = out_dir / "taxon_keys.json"
    tsv_path = out_dir / "resolved_names.tsv"

    cache = _load_cache(cache_path)
    missing = [n for n in names if n not in cache]
    log.info(
        "resolve: %d unique names, %d cached, %d to query",
        len(names), len(names) - len(missing), len(missing),
    )

    for i, name in enumerate(missing, 1):
        try:
            cache[name] = resolve_name(name)
            if cache[name]:
                log.debug("  %-50s → %d match(es)", name, len(cache[name]))
            else:
                log.debug("  %-50s → unresolved", name)
        except Exception as exc:
            log.warning("  [error] %s: %s", name, exc)
            cache[name] = None

        if i % _CACHE_CHECKPOINT_EVERY == 0:
            _save_cache(cache, cache_path)
            log.info("resolve: %d/%d queried (checkpoint saved)", i, len(missing))
        time.sleep(_MATCH_SLEEP)

    _save_cache(cache, cache_path)

    seen: set = set()
    taxon_keys: list[str] = []
    rows = ["input_name\ttaxon_key\tmatched_name\tmatch_type\trank"]
    for name in names:
        entries = cache.get(name) or []
        if not entries:
            rows.append(f"{name}\t\t\tUNRESOLVED\t")
        for e in entries:
            key = str(e.get("key", ""))
            rows.append(f"{name}\t{key}\t{e.get('scientificName', '')}\t{e.get('matchType', '')}\t{e.get('rank', '')}")
            if key and key not in seen:
                seen.add(key)
                taxon_keys.append(key)

    unresolved = [n for n in names if not cache.get(n)]
    log.info(
        "resolve: %d/%d names resolved → %d unique taxon keys (%d unresolved)",
        len(names) - len(unresolved), len(names), len(taxon_keys), len(unresolved),
    )
    if unresolved:
        log.warning("resolve: unresolved names: %s", ", ".join(unresolved))

    keys_path.write_text(json.dumps(taxon_keys, indent=2))
    tsv_path.write_text("\n".join(rows) + "\n")
    log.info("resolve: wrote %s and %s", keys_path, tsv_path)
    return taxon_keys


# ---------------------------------------------------------------------------
# Download request
# ---------------------------------------------------------------------------


def build_predicate(
    taxon_keys: list[str],
    basis_of_record: str | None,
    dataset_keys: list[str] | None,
) -> dict:
    predicates: list[dict] = [
        {"type": "in", "key": "TAXON_KEY", "values": taxon_keys},
    ]
    if basis_of_record:
        predicates.append({"type": "equals", "key": "BASIS_OF_RECORD", "value": basis_of_record})
    predicates.append({"type": "equals", "key": "MEDIA_TYPE", "value": "StillImage"})
    if dataset_keys:
        predicates.append({"type": "in", "key": "DATASET_KEY", "values": dataset_keys})
    return {"type": "and", "predicates": predicates}


def build_payload(user: str, email: str | None, fmt: str, predicate: dict) -> dict:
    return {
        "creator": user,
        "notificationAddresses": [email] if email else [],
        "sendNotification": bool(email),
        "format": fmt,
        "predicate": predicate,
    }


def count_matching_records(predicate: dict) -> int | None:
    """Ask the (unauthenticated) predicate-search endpoint how many records match."""
    try:
        r = _SESSION.post(PREDICATE_SEARCH_URL, json={"predicate": predicate, "limit": 0}, timeout=120)
        r.raise_for_status()
        return int(r.json()["count"])
    except Exception as exc:
        log.warning("dry-run: could not obtain record count: %s", exc)
        return None


def dry_run(payload: dict, user: str, out_dir: Path) -> None:
    request_file = out_dir / "download_request.json"
    request_file.write_text(json.dumps(payload, indent=2))

    count = count_matching_records(payload["predicate"])
    if count is not None:
        log.info("dry-run: predicate matches %s occurrence records", f"{count:,}")

    n_keys = len(payload["predicate"]["predicates"][0]["values"])
    log.info("dry-run: request payload (%d taxon keys) saved to %s", n_keys, request_file)
    print("\n--- download request payload -------------------------------------")
    print(json.dumps(payload, indent=2))
    print("\n--- equivalent command (NOT executed) ----------------------------")
    print(
        " ".join([
            "curl", "-u", shlex.quote(f"{user}:<password>"),
            "-H", shlex.quote("Content-Type: application/json"),
            "-d", f"@{shlex.quote(str(request_file))}",
            DOWNLOAD_REQUEST_URL,
        ])
    )
    print()
    log.info("dry-run: nothing submitted")


def submit_download(payload: dict, auth: HTTPBasicAuth) -> str:
    r = _SESSION.post(DOWNLOAD_REQUEST_URL, json=payload, auth=auth, timeout=120)
    if r.status_code > 203:
        raise RuntimeError(
            f"GBIF download request failed ({r.status_code}): {r.text.strip()} "
            "— check credentials and the number of active downloads on your account."
        )
    return r.text.strip()


def download_meta(key: str) -> dict:
    r = _SESSION.get(f"{DOWNLOAD_META_URL}/{key}", timeout=60)
    r.raise_for_status()
    return r.json()


def wait_for_download(key: str, poll_interval: int) -> dict:
    log.info("poll: waiting for download %s (every %ds)", key, poll_interval)
    while True:
        meta = download_meta(key)
        status = meta.get("status")
        log.info("poll: status=%s  records=%s", status, meta.get("totalRecords", "?"))
        if status == "SUCCEEDED":
            return meta
        if status in ("KILLED", "CANCELLED", "FAILED"):
            raise RuntimeError(f"GBIF download {key} ended with status {status}")
        time.sleep(poll_interval)


def fetch_zip(key: str, dest: Path, expected_size: int | None) -> Path:
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        log.info("fetch: %s already present with expected size — skipping", dest)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{DOWNLOAD_REQUEST_URL}/{key}.zip"
    log.info("fetch: %s → %s (%.1f MB)", url, dest, (expected_size or 0) / 1e6)
    with _SESSION.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        done = 0
        next_report = 0.1
        with tmp.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=_CHUNK):
                fh.write(chunk)
                done += len(chunk)
                if expected_size and done / expected_size >= next_report:
                    log.info("fetch: %3.0f%%  %.1f / %.1f MB", 100 * done / expected_size, done / 1e6, expected_size / 1e6)
                    next_report += 0.1
    tmp.rename(dest)
    log.info("fetch: saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def extract_zip(zip_path: Path, target: Path) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    log.info("extract: %s → %s", zip_path, target)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)
    log.info("extract: done (%d entries)", len(list(target.iterdir())))
    return target


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("species_file", type=Path, help="Text file with one scientific name per line")
    p.add_argument("--user", default=os.environ.get("GBIF_USER"), help="GBIF username (env GBIF_USER)")
    p.add_argument("--password", default=os.environ.get("GBIF_PWD"), help="GBIF password (env GBIF_PWD)")
    p.add_argument("--email", default=os.environ.get("GBIF_EMAIL"), help="Notification email (env GBIF_EMAIL); optional")
    p.add_argument("--out-dir", type=Path, default=Path("dataset"), metavar="DIR", help="Output directory (default: ./dataset)")
    p.add_argument(
        "--dataset-key", action="append", dest="dataset_keys", metavar="KEY",
        help="Restrict to this GBIF dataset key (repeatable; default: PlantNet, iNaturalist, Arter.dk)",
    )
    p.add_argument("--no-dataset-filter", action="store_true", help="Do not restrict by DATASET_KEY")
    p.add_argument("--basis-of-record", default="HUMAN_OBSERVATION", metavar="X", help="BASIS_OF_RECORD filter (default: HUMAN_OBSERVATION)")
    p.add_argument("--any-basis", action="store_true", help="Do not restrict by BASIS_OF_RECORD")
    p.add_argument("--format", default="DWCA", choices=["DWCA", "SIMPLE_CSV"], help="Download format (default: DWCA)")
    p.add_argument("--poll-interval", type=int, default=60, metavar="SEC", help="Seconds between status polls (default: 60)")
    p.add_argument("--resume", metavar="KEY", help="Skip submission and poll/fetch this existing download key")
    p.add_argument("--dry-run", action="store_true", help="Resolve names and print the request without submitting it")
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.user or not args.password:
        sys.exit("GBIF credentials required: pass --user/--password or set GBIF_USER/GBIF_PWD.")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pending_file = out_dir / "download_pending.json"
    complete_file = out_dir / "download_complete.json"

    # 1-2. species list → taxon keys
    names = read_species_list(args.species_file)
    log.info("read %d unique names from %s", len(names), args.species_file)
    taxon_keys = resolve_keys(names, out_dir)
    if not taxon_keys:
        sys.exit("No taxon keys resolved — nothing to download.")

    # 3. predicate + payload
    dataset_keys = None if args.no_dataset_filter else (args.dataset_keys or DEFAULT_DATASET_KEYS)
    basis = None if args.any_basis else args.basis_of_record
    predicate = build_predicate(taxon_keys, basis, dataset_keys)
    payload = build_payload(args.user, args.email, args.format, predicate)

    if args.dry_run:
        dry_run(payload, args.user, out_dir)
        return

    auth = HTTPBasicAuth(args.user, args.password)

    # Restore / resume / submit
    download_key: str | None = args.resume
    if not download_key and pending_file.exists():
        try:
            download_key = json.loads(pending_file.read_text()).get("download_key")
            log.info("resuming pending download %s (from %s)", download_key, pending_file)
        except (json.JSONDecodeError, AttributeError):
            pass
    if not download_key:
        (out_dir / "download_request.json").write_text(json.dumps(payload, indent=2))
        log.info("submitting GBIF download request (%d taxon keys) ...", len(taxon_keys))
        download_key = submit_download(payload, auth)
        pending_file.write_text(json.dumps({"download_key": download_key}))
        log.info("download key = %s  (https://www.gbif.org/occurrence/download/%s)", download_key, download_key)

    # Poll → fetch → extract
    meta = wait_for_download(download_key, args.poll_interval)
    size = meta.get("size")
    zip_path = fetch_zip(download_key, out_dir / f"{download_key}.zip", size)
    extract_zip(zip_path, out_dir / download_key)

    pending_file.unlink(missing_ok=True)
    complete_file.write_text(json.dumps({
        "download_key": download_key,
        "doi": meta.get("doi"),
        "records": meta.get("totalRecords"),
        "size_mb": (size or 0) / 1e6,
        "zip": str(zip_path),
        "extracted_to": str(out_dir / download_key),
    }, indent=2))
    log.info(
        "done — %s records, %.1f MB, DOI %s → %s",
        meta.get("totalRecords"), (size or 0) / 1e6, meta.get("doi"), out_dir / download_key,
    )


if __name__ == "__main__":
    main()