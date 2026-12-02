import argparse
import json
from pathlib import Path

from .client import ReccoBeatsClient
from .enrich import DEFAULT_OUTPUT, enrich_metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description="Enrich Pitchfork metadata with audited ReccoBeats album features.")
    parser.add_argument("--input", type=Path, action="append", help="Repeat for both metadata CSVs; defaults to pitchfork_collection outputs.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, help="Maximum attempted albums per input file; other rows keep empty features.")
    parser.add_argument("--overrides", type=Path, help="CSV with source_id,album_id for manually verified editions.")
    parser.add_argument("--min-coverage", type=float, default=1.0)
    parser.add_argument("--max-search-pages", type=int, default=3)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)
    try:
        client = ReccoBeatsClient(args.output_dir / "cache", delay=args.delay, timeout=args.timeout,
                                 retries=args.retries, offline=args.offline, refresh=args.refresh)
        result = enrich_metadata(args.input, output_dir=args.output_dir, client=client, limit=args.limit,
                                 overrides_path=args.overrides, min_coverage=args.min_coverage,
                                 max_search_pages=args.max_search_pages, progress=lambda s: print(s, flush=True))
        print(json.dumps(result.summary["statuses"], indent=2))
        print(f"Saved results to {result.output_dir}")
        return 130 if result.summary["interrupted"] else 2 if result.summary["statuses"].get("api_error") else 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
