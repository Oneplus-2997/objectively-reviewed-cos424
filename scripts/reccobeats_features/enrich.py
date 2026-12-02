"""Album matching and audited album means for Pitchfork metadata CSVs."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
from uuid import UUID

from .client import ApiError, ReccoBeatsClient


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "outputs/reccobeats_features"
METADATA = ["artist", "album", "reviewauthor", "score", "releaseyear", "reviewdate", "recordlabel", "genre"]
FEATURES = ["danceability", "energy", "key", "loudness", "speechiness", "acousticness", "instrumentalness", "liveness", "valence", "tempo"]
FIELDS = METADATA + FEATURES
AUDIT_FIELDS = ["source_id", "period", "input_row", "artist", "album", "releaseyear", "status", "reason",
                "album_id", "matched_album", "matched_artists", "matched_release_date", "search_complete",
                "expected_tracks", "retrieved_tracks", "feature_tracks", "feature_counts", "min_coverage"]
CANDIDATE_FIELDS = ["source_id", "album_id", "album", "artists", "release_date", "tracks", "title_similarity", "exact_title", "exact_artists", "exact_year"]
TRACK_FIELDS = ["source_id", "album_id", "track_id", "track_title", "spotify_url"] + FEATURES


def normalize(value):
    value = unicodedata.normalize("NFKD", str(value or "")).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in value if not unicodedata.combining(c)).split())


def year(value):
    value = str(value or "")
    return value[:4] if re.fullmatch(r"\d{4}(?:\.0|-[0-9-]+)?", value) else ""


def source_id(row):
    return hashlib.sha256(json.dumps({k: row[k] for k in METADATA}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:32]


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def select_album(row, candidates, *, search_complete=True):
    """Auto-match only one exact title/artist/year candidate in a complete search."""
    artist_sets = {normalize(row["artist"])}
    split = {normalize(a) for a in row["artist"].split(" / ")}
    scored, same_identity = [], []
    for item in candidates:
        artists = [a.get("name", "") for a in item.get("artists", [])]
        actual_artists = {normalize(a) for a in artists}
        exact_title = normalize(item.get("name")) == normalize(row["album"])
        exact_artists = actual_artists in (artist_sets, split)
        exact_year = bool(year(row["releaseyear"])) and year(row["releaseyear"]) == year(item.get("releaseDate"))
        scored.append({"album_id": item.get("id", ""), "album": item.get("name", ""),
                       "artists": " / ".join(artists), "release_date": item.get("releaseDate", ""),
                       "tracks": item.get("totalTracks", ""),
                       "title_similarity": round(SequenceMatcher(None, normalize(row["album"]), normalize(item.get("name"))).ratio(), 4),
                       "exact_title": int(exact_title), "exact_artists": int(exact_artists), "exact_year": int(exact_year)})
        if exact_title and exact_artists:
            same_identity.append((item, exact_year))
    matches = {item["id"]: item for item, same_year in same_identity if same_year}
    if not search_complete:
        return None, "search_incomplete", "Search limit reached; inspect candidates or provide an override.", scored
    if len(matches) == 1:
        return next(iter(matches.values())), "matched", "Exact title, artist(s), and release year.", scored
    if len(matches) > 1:
        return None, "ambiguous_match", "Multiple album IDs match; choose an edition explicitly.", scored
    if same_identity:
        return None, "year_mismatch", "Title and artist match, but release year differs or is unavailable.", scored
    return None, "no_match", "No exact title/artist match; inspect candidates and edition suffixes.", scored


def valid_feature(name, value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return False
    if name == "key":
        return value == int(value) and 0 <= value <= 11
    if name == "tempo":
        return value >= 0
    if name == "loudness":
        return True
    return 0 <= value <= 1


def aggregate_features(tracks, features_by_id, *, expected_tracks, min_coverage=1.0):
    """Use real track counts; -1 key, nulls, and invalid values are missing."""
    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    expected = max(expected_tracks, len(tracks))
    values = {name: [] for name in FEATURES}
    feature_tracks = 0
    for track in tracks:
        features = features_by_id.get(track["id"]) or {}
        if features:
            feature_tracks += 1
        for name in FEATURES:
            value = features.get(name)
            if valid_feature(name, value):
                values[name].append(value)
    means = {name: sum(v) / len(v) if v and expected and len(v) / expected >= min_coverage else ""
             for name, v in values.items()}
    return means, {k: len(v) for k, v in values.items()}, feature_tracks


@dataclass
class EnrichmentResult:
    output_dir: Path
    outputs: dict
    summary: dict


def enrich_metadata(inputs=None, *, output_dir=DEFAULT_OUTPUT, client=None, limit=None,
                    overrides_path=None, min_coverage=1.0, max_search_pages=3, progress=None):
    """Keep every metadata row and write 18-column data files plus audit tables.

    limit restricts attempted rows *per input file*. Remaining rows are retained
    with empty features and status not_processed. No Spotify credentials needed.
    """
    if (limit is not None and limit < 1) or max_search_pages < 1 or not 0 < min_coverage <= 1:
        raise ValueError("invalid limit, search-page limit, or minimum coverage")
    output = Path(output_dir).resolve()
    inputs = list(inputs) if inputs is not None else [
        REPO_ROOT / "outputs/pitchfork_collection/metadata_2023.csv",
        REPO_ROOT / "outputs/pitchfork_collection/metadata_2024_present.csv",
    ]
    loaded, periods = [], set()
    for path in map(Path, inputs):
        period = path.stem.removeprefix("metadata_")
        if period in periods:
            raise ValueError("input files must have distinct period names")
        periods.add(period)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not set(METADATA).issubset(reader.fieldnames or []):
                raise ValueError(f"{path}: missing metadata columns")
            rows = [{k: row[k] for k in METADATA} for row in reader]
        if path.resolve() == output / f"data_{period}.csv":
            raise ValueError("output would overwrite an input file")
        loaded.append((path, period, rows))
    overrides = {}
    if overrides_path:
        with Path(overrides_path).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"source_id", "album_id"}.issubset(reader.fieldnames or []):
                raise ValueError("override CSV needs source_id and album_id")
            for item in reader:
                overrides[item["source_id"]] = str(UUID(item["album_id"]))
    client = client or ReccoBeatsClient(output / "cache")
    audits, suggestions, track_rows, failures, outputs = [], [], [], [], {}
    statuses = Counter()
    attempted = 0
    interrupted = False
    for path, period, rows in loaded:
        enriched = []
        for number, row in enumerate(rows, 1):
            sid = source_id(row)
            result = {**row, **dict.fromkeys(FEATURES, "")}
            audit = dict.fromkeys(AUDIT_FIELDS, "")
            audit.update(source_id=sid, period=period, input_row=number, artist=row["artist"],
                         album=row["album"], releaseyear=row["releaseyear"], min_coverage=min_coverage)
            if interrupted or (limit is not None and number > limit):
                audit.update(status="not_processed", reason="Interrupted or sample limit reached.")
            else:
                attempted += 1
                try:
                    if sid in overrides:
                        album = client.get(f"/album/{overrides[sid]}")
                        audit.update(status="matched", reason="Manual album-ID override.", search_complete="manual")
                    else:
                        candidates, complete = client.pages("/album/search", searchText=row["album"], max_pages=max_search_pages)
                        album, status, reason, scored = select_album(row, candidates, search_complete=complete)
                        audit.update(status=status, reason=reason, search_complete=int(complete))
                        suggestions.extend({"source_id": sid, **c} for c in scored)
                    if album:
                        album_id = str(UUID(album["id"]))
                        audit.update(album_id=album_id, matched_album=album.get("name", ""),
                                     matched_artists=" / ".join(a.get("name", "") for a in album.get("artists", [])),
                                     matched_release_date=album.get("releaseDate", ""))
                        tracks, complete = client.pages(f"/album/{album_id}/track")
                        tracks = list({t["id"]: t for t in tracks if t.get("id")}.values())
                        expected = int(album.get("totalTracks") or len(tracks))
                        audit.update(expected_tracks=expected, retrieved_tracks=len(tracks))
                        if not complete or not tracks or len(tracks) != expected:
                            audit.update(status="incomplete_tracks", reason="Track pagination/count does not match the album; no means exported.")
                        else:
                            features = {}
                            for offset in range(0, len(tracks), 10):
                                batch = tracks[offset:offset + 10]
                                response = client.get("/audio-features", ids=",".join(t["id"] for t in batch))
                                if not isinstance(response, dict) or not isinstance(response.get("content"), list):
                                    raise ApiError("unexpected audio-feature response")
                                features.update({f["id"]: f for f in response["content"] if isinstance(f, dict) and f.get("id")})
                            means, counts, feature_count = aggregate_features(tracks, features, expected_tracks=expected,
                                                                            min_coverage=min_coverage)
                            result.update(means)
                            audit.update(feature_tracks=feature_count, feature_counts=json.dumps(counts, sort_keys=True))
                            audit["status"] = "complete" if all(counts[f] == expected for f in FEATURES) else "partial_features"
                            audit["reason"] += " Missing values remain empty; means follow the configured coverage threshold."
                            for track in tracks:
                                f = features.get(track["id"]) or {}
                                track_rows.append({"source_id": sid, "album_id": album_id, "track_id": track["id"],
                                                   "track_title": track.get("trackTitle", ""), "spotify_url": f.get("href", ""),
                                                   **{k: f[k] if valid_feature(k, f.get(k)) else "" for k in FEATURES}})
                except KeyboardInterrupt:
                    interrupted = True
                    audit.update(status="interrupted", reason="Collection interrupted; rerun to reuse cached responses.")
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    audit.update(status="api_error", reason=str(exc))
                    failures.append({"source_id": sid, "period": period, "input_row": number, "error": str(exc)})
            enriched.append(result)
            audits.append(audit)
            statuses[audit["status"]] += 1
            if progress and audit["status"] != "not_processed":
                progress(f"{period} {number}/{len(rows)}: {row['artist']} — {row['album']}: {audit['status']}")
        destination = output / f"data_{period}.csv"
        write_csv(destination, FIELDS, enriched)
        outputs[period] = destination
    write_csv(output / "album_audit.csv", AUDIT_FIELDS, audits)
    write_csv(output / "album_candidates.csv", CANDIDATE_FIELDS, suggestions)
    write_csv(output / "track_features.csv", TRACK_FIELDS, track_rows)
    write_csv(output / "failures.csv", ["source_id", "period", "input_row", "error"], failures)
    summary = {"provider": "ReccoBeats", "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "inputs": {period: {"path": str(path.resolve()), "rows": len(rows)} for path, period, rows in loaded},
               "attempted_rows": attempted, "statuses": dict(statuses), "interrupted": interrupted,
               "limit_per_file": limit, "min_feature_coverage": min_coverage, "max_search_pages": max_search_pages,
               "features": FEATURES, "aggregation": "unweighted track mean; key -1 treated as missing",
               "source_id_definition": "SHA-256 of the eight metadata fields, truncated to 32 hex characters",
               "comparability": "Provider values are not established as equivalent to historical Spotify measurements."}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return EnrichmentResult(output, outputs, summary)
