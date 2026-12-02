import csv
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.reccobeats_features import ReccoBeatsClient, aggregate_features, enrich_metadata, select_album
from scripts.reccobeats_features.enrich import FEATURES, FIELDS, METADATA, source_id, write_csv


ALBUM = "00000000-0000-0000-0000-000000000001"


def metadata(artist="Artist", album="Album", year="2023"):
    return dict(zip(METADATA, [artist, album, "Writer", "8.0", year, "2023-01-01", "Label", "Rock"]))


def candidate(artist="Artist", album="Album", year="2023", identifier=ALBUM, tracks=2):
    return {"id": identifier, "name": album, "artists": [{"name": artist}], "releaseDate": year, "totalTracks": tracks}


def features(identifier, offset=0):
    return {"id": identifier, **dict.fromkeys(FEATURES, 0.2 + offset),
            "key": 4 + offset, "tempo": 100 + offset, "loudness": -10 + offset}


class FakeClient:
    def __init__(self, *, partial=False, incomplete=False):
        self.partial, self.incomplete = partial, incomplete

    def pages(self, path, **kwargs):
        if path == "/album/search":
            return [candidate(album=kwargs["searchText"])], True
        return ([{"id": "one", "trackTitle": "One"}] if self.incomplete else
                [{"id": "one", "trackTitle": "One"}, {"id": "two", "trackTitle": "Two"}]), True

    def get(self, path, **kwargs):
        if path.startswith("/album/"):
            return candidate(year="2024")
        return {"content": [features("one")] if self.partial else [features("two"), features("one")]}


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "metadata_2023.csv"

    def read(self, path):
        with Path(path).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_matching_needs_exact_artist_title_year_and_unambiguous_complete_search(self):
        correct = candidate()
        album, status, _, _ = select_album(metadata(), [candidate(artist="Other"), correct])
        self.assertEqual(album, correct)
        self.assertEqual(status, "matched")
        self.assertEqual(select_album(metadata(), [candidate(year="2024")])[1], "year_mismatch")
        self.assertEqual(select_album(metadata(), [candidate(album="Album (Remastered)")])[1], "no_match")
        self.assertEqual(select_album(metadata(), [correct], search_complete=False)[1], "search_incomplete")
        self.assertEqual(select_album(metadata(), [correct, candidate(identifier="another")])[1], "ambiguous_match")

    def test_feature_means_use_valid_track_counts_and_explicit_coverage(self):
        one = features("one")
        two = features("two")
        one.update(acousticness=0.8, danceability=0.1, tempo=100, key=-1)
        two.update(acousticness=0.6, danceability=0.3, tempo=140, key=6)
        tracks = [{"id": "one"}, {"id": "two"}]
        means, counts, _ = aggregate_features(tracks, {"one": one, "two": two}, expected_tracks=2)
        self.assertAlmostEqual(means["acousticness"], 0.7)
        self.assertAlmostEqual(means["danceability"], 0.2)
        self.assertEqual(means["tempo"], 120)
        self.assertEqual(means["key"], "")
        self.assertEqual(counts["key"], 1)
        partial, _, _ = aggregate_features(tracks, {"one": one, "two": two}, expected_tracks=2, min_coverage=0.5)
        self.assertEqual(partial["key"], 6)

    def test_pipeline_preserves_metadata_rows_order_and_exact_source_schema(self):
        rows = [metadata(album="First"), metadata(album="Second"), metadata(album="First")]
        write_csv(self.input, METADATA, rows)
        result = enrich_metadata([self.input], output_dir=self.root / "output", client=FakeClient())
        output = self.read(result.outputs["2023"])
        self.assertEqual([r["album"] for r in output], ["First", "Second", "First"])
        self.assertEqual([{k: r[k] for k in METADATA} for r in output], rows)
        self.assertEqual(list(output[0]), FIELDS)
        self.assertEqual(result.summary["statuses"], {"complete": 3})
        self.assertEqual(len(self.read(result.output_dir / "track_features.csv")), 6)

    def test_missing_features_are_not_silently_averaged_or_filled_with_zero(self):
        write_csv(self.input, METADATA, [metadata()])
        result = enrich_metadata([self.input], output_dir=self.root / "partial", client=FakeClient(partial=True))
        row = self.read(result.outputs["2023"])[0]
        self.assertTrue(all(row[k] == "" for k in FEATURES))
        self.assertEqual(result.summary["statuses"], {"partial_features": 1})
        result = enrich_metadata([self.input], output_dir=self.root / "allowed", client=FakeClient(partial=True), min_coverage=0.5)
        self.assertEqual(self.read(result.outputs["2023"])[0]["tempo"], "100.0")

    def test_incomplete_track_list_and_sample_limits_are_reported(self):
        write_csv(self.input, METADATA, [metadata(album="First"), metadata(album="Second")])
        result = enrich_metadata([self.input], output_dir=self.root / "output", client=FakeClient(incomplete=True), limit=1)
        self.assertEqual(result.summary["statuses"], {"incomplete_tracks": 1, "not_processed": 1})
        self.assertEqual(len(self.read(result.outputs["2023"])), 2)
        self.assertTrue(all(r["tempo"] == "" for r in self.read(result.outputs["2023"])))

    def test_manual_album_override_is_explicitly_recorded(self):
        row = metadata()
        write_csv(self.input, METADATA, [row])
        override = self.root / "overrides.csv"
        write_csv(override, ["source_id", "album_id"], [{"source_id": source_id(row), "album_id": ALBUM}])
        result = enrich_metadata([self.input], output_dir=self.root / "output", client=FakeClient(), overrides_path=override)
        audit = self.read(result.output_dir / "album_audit.csv")[0]
        self.assertIn("Manual album-ID override", audit["reason"])
        self.assertEqual(audit["matched_release_date"], "2024")

    def test_api_errors_preserve_source_rows(self):
        write_csv(self.input, METADATA, [metadata()])
        client = FakeClient()
        with patch.object(client, "pages", side_effect=OSError("unavailable")):
            result = enrich_metadata([self.input], output_dir=self.root / "output", client=client)
        self.assertEqual(result.summary["statuses"], {"api_error": 1})
        self.assertEqual(len(self.read(result.outputs["2023"])), 1)
        self.assertEqual(len(self.read(result.output_dir / "failures.csv")), 1)

    def test_pagination_and_offline_response_cache(self):
        client = ReccoBeatsClient(self.root / "cache", delay=0)
        blocks = [{"content": [{"id": "one"}], "totalPages": 2, "totalElements": 2},
                  {"content": [{"id": "two"}], "totalPages": 2, "totalElements": 2}]
        with patch.object(client, "get", side_effect=blocks):
            items, complete = client.pages("/album/search", searchText="A")
        self.assertTrue(complete)
        self.assertEqual([i["id"] for i in items], ["one", "two"])
        with patch.object(client, "get", return_value=blocks[0]):
            self.assertFalse(client.pages("/album/search", max_pages=1)[1])
        with patch("scripts.reccobeats_features.client.urlopen", return_value=BytesIO(b'{"content": []}')):
            self.assertEqual(client.get("/album/search", searchText="A"), {"content": []})
        with patch("scripts.reccobeats_features.client.urlopen") as network:
            offline = ReccoBeatsClient(self.root / "cache", offline=True)
            self.assertEqual(offline.get("/album/search", searchText="A"), {"content": []})
            network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
