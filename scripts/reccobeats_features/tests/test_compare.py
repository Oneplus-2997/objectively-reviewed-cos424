import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

from scripts.reccobeats_features.compare import (agreement_metrics, compare_dataset,
                                                 ranks, select_sample)
from scripts.reccobeats_features.enrich import FEATURES, FIELDS, write_csv
from scripts.reccobeats_features.tests.test_features import FakeClient, features, metadata


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "data.csv"

    def read(self, path):
        with Path(path).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def original(self, album="Album", **changes):
        return {**metadata(album=album), **{k: features("one")[k] for k in FEATURES}, **changes}

    def test_agreement_distinguishes_perfect_correlation_from_systematic_bias(self):
        pairs = [(1, 2), (2, 3), (3, 4)]
        result = agreement_metrics("tempo", pairs, tolerance=0.9, min_pairs=3)
        self.assertAlmostEqual(result["pearson_r"], 1)
        self.assertAlmostEqual(result["spearman_r"], 1)
        self.assertAlmostEqual(result["concordance_ccc"], 4 / 7)
        for field in ["bias", "mae", "rmse", "loa_lower", "loa_upper"]:
            self.assertEqual(result[field], 1)
        self.assertEqual(result["fraction_within_tolerance"], 0)
        self.assertEqual(result["margin_assessment"], "exceeds_descriptive_margin")
        self.assertEqual(agreement_metrics("tempo", pairs, tolerance=1, min_pairs=3)["margin_assessment"], "meets_descriptive_margin")
        self.assertEqual(agreement_metrics("tempo", pairs, tolerance=1)["margin_assessment"], "insufficient_pairs")
        self.assertEqual(agreement_metrics("tempo", pairs)["margin_assessment"], "not_assessed")

    def test_tied_ranks_constant_values_and_empty_samples_are_defined(self):
        self.assertEqual(ranks([3, 1, 1, 2]), [4, 1.5, 1.5, 3])
        for pairs in [[], [(1, 1)], [(1, 1), (1, 1)]]:
            result = agreement_metrics("energy", pairs)
            self.assertEqual(result["pearson_r"], "")
            self.assertEqual(result["concordance_ccc"], "")
            self.assertEqual(result["n_pairs"], len(pairs))
            self.assertTrue(all(not isinstance(v, float) or math.isfinite(v) for v in result.values()))
        self.assertEqual(agreement_metrics("energy", [(0.2, 0.2), (0.7, 0.7)])["concordance_ccc"], 1)

    def test_sampling_is_reproducible_and_deduplicates_album_identities(self):
        rows = [self.original(album=str(i)) for i in range(20)]
        rows += [self.original(album=" 0! ", reviewauthor="Another writer"), self.original(artist="")]
        a, stats = select_sample(rows, sample_size=5, seed=8)
        b, _ = select_sample(rows, sample_size=5, seed=8)
        c, _ = select_sample(rows, sample_size=5, seed=9)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(stats["eligible_unique_albums"], 20)
        self.assertEqual(stats["excluded"], {"duplicate_album_identity": 1, "missing_album_identity": 1})
        self.assertEqual(len(select_sample(rows, sample_size=None)[0]), 20)

    def test_pipeline_preserves_original_and_excludes_sentinels_per_feature(self):
        rows = [self.original(album="First", key=4.5, loudness=-1, energy="nan", danceability=-1),
                self.original(album="Missing", **dict.fromkeys(FEATURES, -1)),
                self.original(album="First", reviewauthor="Duplicate review")]
        write_csv(self.input, FIELDS, rows)
        snapshot = self.input.read_bytes()
        output = self.root / "comparison"
        summary = compare_dataset(self.input, output_dir=output, sample_size=None, client=FakeClient())
        self.assertEqual(self.input.read_bytes(), snapshot)
        self.assertEqual(summary["input_sha256"], hashlib.sha256(snapshot).hexdigest())
        self.assertEqual(summary["sampling"]["selected_albums"], 2)
        self.assertEqual(summary["collection_statuses"], {"complete": 2})
        metrics = {r["feature"]: r for r in summary["metrics"]}
        self.assertEqual(metrics["energy"]["n_pairs"], 0)
        self.assertEqual(metrics["danceability"]["invalid_original"], 2)
        self.assertEqual(metrics["key"]["n_pairs"], 1)  # Fractional original mean is valid.
        self.assertEqual(metrics["key"]["mae"], 0.5)
        self.assertEqual(metrics["loudness"]["n_pairs"], 1)  # A lone -1 dB is valid.
        self.assertEqual(metrics["loudness"]["bias"], -9)
        self.assertEqual(list(self.read(output / "data_original_sample.csv")[0]), FIELDS)
        self.assertEqual([r["original_row"] for r in self.read(output / "sample_manifest.csv")], ["1", "2"])
        self.assertEqual(len(self.read(output / "paired_features.csv")), 20)
        self.assertEqual(json.loads((output / "comparison_summary.json").read_text())["metrics"], summary["metrics"])

    def test_unmatched_albums_are_retained_and_not_replaced(self):
        class MatchOne(FakeClient):
            def pages(self, path, **kwargs):
                if path == "/album/search" and kwargs["searchText"] == "Unavailable":
                    return [], True
                return super().pages(path, **kwargs)

        write_csv(self.input, FIELDS, [self.original(album="Available"), self.original(album="Unavailable")])
        summary = compare_dataset(self.input, output_dir=self.root / "out", sample_size=None, client=MatchOne())
        self.assertEqual(summary["collection_statuses"], {"complete": 1, "no_match": 1})
        for metric in summary["metrics"]:
            self.assertEqual(metric["n_pairs"], 1)
            self.assertEqual(metric["unavailable_reccobeats"], 1)
        self.assertEqual(len(self.read(self.root / "out/data_original_sample.csv")), 2)

    def test_missing_track_features_do_not_enter_comparison_as_partial_means(self):
        write_csv(self.input, FIELDS, [self.original()])
        summary = compare_dataset(self.input, output_dir=self.root / "out", client=FakeClient(partial=True))
        self.assertEqual(summary["collection_statuses"], {"partial_features": 1})
        self.assertTrue(all(r["n_pairs"] == 0 and r["unavailable_reccobeats"] == 1 for r in summary["metrics"]))

    def test_invalid_options_and_source_overwrite_are_rejected_before_writes(self):
        write_csv(self.input, FIELDS, [self.original()])
        for kwargs in [{"sample_size": 0}, {"min_pairs": 1}, {"required_fraction": 0},
                       {"tolerances": {"tempo": float("nan")}}, {"tolerances": {"unknown": 1}}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                compare_dataset(self.input, output_dir=self.root / "out", client=FakeClient(), **kwargs)
        self.assertFalse((self.root / "out").exists())
        renamed = self.root / "original_sample.csv"
        self.input.rename(renamed)
        before = renamed.read_bytes()
        with self.assertRaises(ValueError):
            compare_dataset(renamed, output_dir=self.root, client=FakeClient())
        self.assertEqual(renamed.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
