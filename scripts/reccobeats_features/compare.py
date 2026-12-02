"""Replicate a reproducible sample of data.csv and assess feature agreement.

Run from the repository root: python3 -m scripts.reccobeats_features.compare
Only the standard library is required. No Spotify credentials are needed.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import random
import statistics

from .client import ReccoBeatsClient
from .enrich import (FEATURES, FIELDS, METADATA, REPO_ROOT, enrich_metadata,
                     normalize, source_id, write_csv, year)


DEFAULT_OUTPUT = REPO_ROOT / "outputs/reccobeats_comparison"
PAIR_FIELDS = ["original_row", "source_id", "artist", "album", "album_id", "collection_status",
               "feature", "original", "reccobeats", "difference", "absolute_error", "pair_mean",
               "valid_original", "valid_reccobeats", "exclusion"]
METRIC_FIELDS = ["feature", "units", "n_pairs", "invalid_original", "unavailable_reccobeats",
                 "original_mean", "reccobeats_mean", "bias", "mae", "rmse", "median_absolute_error",
                 "max_absolute_error", "original_sd", "rmse_over_original_sd", "pearson_r", "spearman_r",
                 "concordance_ccc", "difference_sd", "loa_lower", "loa_upper", "fraction_within_1e_6",
                 "absolute_tolerance", "fraction_within_tolerance", "margin_assessment"]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames or [], list(reader)


def numeric(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def valid_mean(feature, value):
    """Album key means can be fractional; loudness legitimately is negative."""
    if value is None:
        return False
    if feature == "key":
        return 0 <= value <= 11
    if feature == "loudness":
        return True
    if feature == "tempo":
        return value >= 0
    return 0 <= value <= 1


def select_sample(rows, sample_size=50, seed=2026):
    """Sample unique artist/title/year identities before seeing API outcomes.

    Original row numbers start at one, excluding the CSV header. Keep the first
    row for duplicate identities so repeated reviews do not inflate agreement.
    """
    if sample_size is not None and sample_size < 1:
        raise ValueError("sample_size must be positive, or None for all albums")
    seen, eligible, excluded = set(), [], Counter()
    for number, row in enumerate(rows, 1):
        identity = normalize(row["artist"]), normalize(row["album"]), year(row["releaseyear"])
        if not all(identity):
            excluded["missing_album_identity"] += 1
        elif identity in seen:
            excluded["duplicate_album_identity"] += 1
        else:
            seen.add(identity)
            eligible.append((number, row))
    selected = eligible if sample_size is None or sample_size >= len(eligible) else random.Random(seed).sample(eligible, sample_size)
    return selected, {"input_rows": len(rows), "eligible_unique_albums": len(eligible),
                      "excluded": dict(excluded), "selected_albums": len(selected)}


def ranks(values):
    """Average ranks for ties, for Spearman correlation."""
    order = sorted(range(len(values)), key=values.__getitem__)
    result, start = [0.0] * len(values), 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            result[index] = (start + 1 + end) / 2
        start = end
    return result


def pearson(x, y):
    if len(x) < 2:
        return ""
    mx, my = statistics.mean(x), statistics.mean(y)
    xx = math.fsum((v - mx) ** 2 for v in x)
    yy = math.fsum((v - my) ** 2 for v in y)
    if not xx or not yy:
        return ""
    return max(-1.0, min(1.0, math.fsum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(xx * yy)))


def agreement_metrics(feature, pairs, *, tolerance=None, min_pairs=30, required_fraction=0.95):
    """Descriptive agreement, with optional user-defined absolute margins.

    Differences are ReccoBeats minus original. Limits of agreement use sample
    SD and +/-1.96 SD; they are approximate, not confidence intervals.
    """
    result = dict.fromkeys(METRIC_FIELDS, "")
    result.update(feature=feature, units={"tempo": "BPM", "loudness": "dB", "key": "mean pitch-class code"}.get(feature, "0-1"),
                  n_pairs=len(pairs), absolute_tolerance="" if tolerance is None else tolerance,
                  margin_assessment="not_assessed" if tolerance is None else "insufficient_pairs")
    if not pairs:
        return result
    x, y = [p[0] for p in pairs], [p[1] for p in pairs]
    differences = [b - a for a, b in pairs]
    errors = [abs(d) for d in differences]
    mx, my = statistics.mean(x), statistics.mean(y)
    bias, rmse = statistics.mean(differences), math.sqrt(statistics.mean(d * d for d in differences))
    result.update(original_mean=mx, reccobeats_mean=my, bias=bias, mae=statistics.mean(errors), rmse=rmse,
                  median_absolute_error=statistics.median(errors), max_absolute_error=max(errors),
                  pearson_r=pearson(x, y), spearman_r=pearson(ranks(x), ranks(y)),
                  fraction_within_1e_6=sum(e <= 1e-6 for e in errors) / len(errors))
    if len(pairs) >= 2:
        sd, dsd = statistics.stdev(x), statistics.stdev(differences)
        denominator = statistics.pvariance(x) + statistics.pvariance(y) + (mx - my) ** 2
        covariance = statistics.mean((a - mx) * (b - my) for a, b in pairs)
        result.update(original_sd=sd, rmse_over_original_sd=rmse / sd if sd else "",
                      concordance_ccc=2 * covariance / denominator if denominator else "",
                      difference_sd=dsd, loa_lower=bias - 1.96 * dsd, loa_upper=bias + 1.96 * dsd)
    if tolerance is not None:
        fraction = sum(e <= tolerance for e in errors) / len(errors)
        result["fraction_within_tolerance"] = fraction
        if len(pairs) >= min_pairs:
            result["margin_assessment"] = "meets_descriptive_margin" if fraction >= required_fraction else "exceeds_descriptive_margin"
    return result


def compare_dataset(input_path=REPO_ROOT / "data.csv", *, output_dir=DEFAULT_OUTPUT,
                    sample_size=50, seed=2026, client=None, overrides_path=None,
                    max_search_pages=3, tolerances=None, min_pairs=30,
                    required_fraction=0.95, progress=None):
    """Collect album means, export paired measurements, and report agreement.

    Full track coverage is mandatory for each exported feature. Failed matches
    remain in the sample; they are never replaced with easier-to-match albums.
    """
    tolerances = {} if tolerances is None else dict(tolerances)
    if min_pairs < 2 or not 0 < required_fraction <= 1 or max_search_pages < 1:
        raise ValueError("min_pairs must be >=2, required_fraction in (0,1], and max_search_pages positive")
    if set(tolerances) - set(FEATURES) or any(isinstance(v, bool) or numeric(v) is None or float(v) < 0 for v in tolerances.values()):
        raise ValueError("tolerances must map known feature names to finite nonnegative absolute differences")
    tolerances = {k: float(v) for k, v in tolerances.items()}
    input_path, output = Path(input_path).resolve(), Path(output_dir).resolve()
    generated = {"metadata_original_sample.csv", "original_sample.csv", "sample_manifest.csv", "data_original_sample.csv",
                 "paired_features.csv", "feature_comparison.csv", "comparison_summary.json", "album_audit.csv",
                 "album_candidates.csv", "track_features.csv", "failures.csv", "summary.json"}
    if input_path.parent == output and input_path.name in generated:
        raise ValueError("comparison output would overwrite the source dataset")
    # Hash the exact snapshot read, so a later source edit cannot change provenance.
    snapshot = input_path.read_bytes()
    reader = csv.DictReader(StringIO(snapshot.decode("utf-8-sig"), newline=""))
    if not set(FIELDS).issubset(reader.fieldnames or []):
        raise ValueError("source dataset must contain all 18 data.csv columns")
    rows = [{k: row[k] for k in FIELDS} for row in reader]
    sample, sampling = select_sample(rows, sample_size, seed)
    if not sample:
        raise ValueError("source dataset has no eligible artist/album/year identities")
    manifest = [{"original_row": number, "source_id": source_id(row), **{k: row[k] for k in ["artist", "album", "releaseyear"]}}
                for number, row in sample]
    write_csv(output / "sample_manifest.csv", list(manifest[0]), manifest)
    write_csv(output / "original_sample.csv", FIELDS, [row for _, row in sample])
    metadata_path = output / "metadata_original_sample.csv"
    write_csv(metadata_path, METADATA, [{k: row[k] for k in METADATA} for _, row in sample])
    collection = enrich_metadata([metadata_path], output_dir=output, client=client, overrides_path=overrides_path,
                                 min_coverage=1.0, max_search_pages=max_search_pages, progress=progress)
    _, replicated = read_csv(collection.outputs["original_sample"])
    _, audits = read_csv(output / "album_audit.csv")
    replicas = {source_id(row): row for row in replicated}
    audits = {row["source_id"]: row for row in audits}
    paired, values = [], {k: [] for k in FEATURES}
    invalid_original, unavailable = Counter(), Counter()
    for number, original in sample:
        sid = source_id(original)
        replica, audit = replicas[sid], audits[sid]
        old = {k: numeric(original[k]) for k in FEATURES}
        missing_row = all(v == -1 for v in old.values())
        for feature in FEATURES:
            a, b = old[feature], numeric(replica[feature])
            valid_a = not missing_row and valid_mean(feature, a)
            valid_b = audit["status"] in {"complete", "partial_features"} and valid_mean(feature, b)
            invalid_original[feature] += not valid_a
            unavailable[feature] += not valid_b
            usable = valid_a and valid_b
            if usable:
                values[feature].append((a, b))
            paired.append({"original_row": number, "source_id": sid, "artist": original["artist"], "album": original["album"],
                           "album_id": audit["album_id"], "collection_status": audit["status"], "feature": feature,
                           "original": original[feature], "reccobeats": replica[feature],
                           "difference": b - a if usable else "", "absolute_error": abs(b - a) if usable else "",
                           "pair_mean": (a + b) / 2 if usable else "", "valid_original": int(valid_a), "valid_reccobeats": int(valid_b),
                           "exclusion": ";".join((["invalid_original"] if not valid_a else []) + (["unavailable_reccobeats"] if not valid_b else []))})
    metrics = []
    for feature in FEATURES:
        item = agreement_metrics(feature, values[feature], tolerance=tolerances.get(feature),
                                 min_pairs=min_pairs, required_fraction=required_fraction)
        item.update(invalid_original=invalid_original[feature], unavailable_reccobeats=unavailable[feature])
        metrics.append(item)
    write_csv(output / "paired_features.csv", PAIR_FIELDS, paired)
    write_csv(output / "feature_comparison.csv", METRIC_FIELDS, metrics)
    summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "input": str(input_path),
               "input_sha256": hashlib.sha256(snapshot).hexdigest(), "output_dir": str(output),
               "sampling": {**sampling, "seed": seed, "requested_sample_size": sample_size,
                            "method": "Uniform random sample without replacement of unique normalized artist/title/year identities; first original row per identity."},
               "collection_statuses": collection.summary["statuses"], "interrupted": collection.summary["interrupted"],
               "min_pairs_for_margin_assessment": min_pairs, "required_fraction_within_tolerance": required_fraction,
               "tolerances": tolerances, "metrics": metrics,
               "interpretation": [
                   "Descriptive comparison of matched albums, not proof of equivalence between providers or for unmatched albums.",
                   "Correlation measures association; bias, errors, concordance, and limits of agreement assess numerical agreement.",
                   "Differences are ReccoBeats minus original; all features require full track coverage. Invalid values are excluded feature by feature.",
                   "Original rows with all ten values equal to -1 are missing; other negative loudness values are valid. Exclusion counts may overlap.",
                   "Original album IDs, editions, and track lists are unavailable, so edition and aggregation differences cannot be isolated from provider differences.",
                   "Key is a legacy mean of pitch-class codes, not a musical key; its comparison is diagnostic only.",
                   "Limits of agreement are bias +/-1.96 sample SD, assuming approximately normal differences; they are not confidence intervals.",
                   "Optional margins must be chosen for the intended analysis before inspecting results. Margin assessments are observed-sample screens, not statistical equivalence tests.",
                   "No default scientific tolerances are assumed. The 1e-6 fraction only describes numerical replication.",
               ]}
    (output / "comparison_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "data.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sample-size", type=int, default=50)
    group.add_argument("--all", action="store_true", help="Attempt every unique album; potentially many API calls.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overrides", type=Path, help="Verified source_id,album_id CSV, as for the enrichment command.")
    parser.add_argument("--tolerances", type=Path, help="JSON object mapping features to acceptable absolute differences; no assumed defaults.")
    parser.add_argument("--min-pairs", type=int, default=30, help="Minimum pairs for descriptive margin assessment, not a power calculation.")
    parser.add_argument("--required-fraction", type=float, default=0.95)
    parser.add_argument("--max-search-pages", type=int, default=3)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)
    try:
        tolerances = json.loads(args.tolerances.read_text(encoding="utf-8")) if args.tolerances else None
        if tolerances is not None and not isinstance(tolerances, dict):
            raise ValueError("tolerances JSON must be an object")
        client = ReccoBeatsClient(args.output_dir / "cache", delay=args.delay, timeout=args.timeout,
                                 retries=args.retries, offline=args.offline, refresh=args.refresh)
        summary = compare_dataset(args.input, output_dir=args.output_dir, sample_size=None if args.all else args.sample_size,
                                  seed=args.seed, client=client, overrides_path=args.overrides, tolerances=tolerances,
                                  min_pairs=args.min_pairs, required_fraction=args.required_fraction,
                                  max_search_pages=args.max_search_pages, progress=lambda s: print(s, flush=True))
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print("\nFeature          Pairs        MAE    Pearson        CCC")
    for row in summary["metrics"]:
        rendered = [f"{row[k]:.5g}" if isinstance(row[k], (float, int)) else "n/a" for k in ["mae", "pearson_r", "concordance_ccc"]]
        print(f"{row['feature']:<16} {row['n_pairs']:>5} {rendered[0]:>10} {rendered[1]:>10} {rendered[2]:>10}")
    print(f"\nCollection statuses: {summary['collection_statuses']}")
    print(f"Saved comparison to {summary['output_dir']}")
    print("These are descriptive results for matched albums; they do not establish provider equivalence.")
    if summary["interrupted"]:
        return 130
    if summary["collection_statuses"].get("api_error") or not any(row["n_pairs"] for row in summary["metrics"]):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
