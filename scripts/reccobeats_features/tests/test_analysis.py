import importlib.util
from pathlib import Path
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ["numpy", "pandas", "scipy", "sklearn"])
if AVAILABLE:
    import numpy as np
    import pandas as pd
    from scripts.reccobeats_features.analyze import (CONTINUOUS, calibration_experiment,
                                                    cross_album_fingerprints, grouped_split,
                                                    load_validated)
    from scripts.reccobeats_features.compare import compare_dataset
    from scripts.reccobeats_features.enrich import FEATURES, FIELDS, write_csv
    from scripts.reccobeats_features.tests.test_features import FakeClient, features, metadata


@unittest.skipUnless(AVAILABLE, "Analysis dependencies from requirements.txt are not installed")
class AnalysisTests(unittest.TestCase):
    def test_same_normalized_artist_never_crosses_partitions(self):
        names = [f"Artist {i}" for i in range(40)]
        split = grouped_split(names + ["ARTIST 0!", " artist 1 "])
        self.assertEqual(split[0], split[-2])
        self.assertEqual(split[1], split[-1])
        self.assertEqual(set(split), {"train", "validation", "test"})
        np.testing.assert_array_equal(split, grouped_split(names + ["ARTIST 0!", " artist 1 "]))

    def test_real_affine_difference_is_recovered_without_test_target_leakage(self):
        generator = np.random.default_rng(42)
        reconstructed = pd.DataFrame({name: generator.uniform(.1, .6, 100) for name in CONTINUOUS})
        reconstructed["tempo"] = generator.uniform(70, 160, 100)
        reconstructed["loudness"] = generator.uniform(-20, -4, 100)
        original = .6 * reconstructed + .2
        artists = [f"Artist {i // 2}" for i in range(100)]
        scores, parameters, selections, split = calibration_experiment(original, reconstructed, artists)
        linear = scores[(scores.model == "linear") & (scores.partition == "test")]
        raw = scores[(scores.model == "identity") & (scores.partition == "test")]
        self.assertTrue((linear.mae < 1e-9).all())
        self.assertTrue((raw.mae > .01).all())
        self.assertTrue((selections.shortlisted_model != "identity").all())
        changed = original.copy()
        changed.loc[split == "test", "danceability"] = .99
        scores2, parameters2, selections2, _ = calibration_experiment(changed, reconstructed, artists)
        self.assertEqual(parameters, parameters2)
        pd.testing.assert_frame_equal(scores[scores.partition == "validation"].reset_index(drop=True),
                                      scores2[scores2.partition == "validation"].reset_index(drop=True))
        pd.testing.assert_frame_equal(selections, selections2)

    def test_cross_album_vectors_are_review_leads_not_self_matches(self):
        rows = []
        for number in range(2):
            row = {**metadata(album=f"Album {number}"), **{k: features("one", number * .1)[k] for k in FEATURES}}
            rows.append(row)
        original = pd.DataFrame(rows, index=pd.Index([1, 2], name="original_row"))
        new = pd.DataFrame([original.loc[2, FEATURES].astype(float)], index=["first"])
        meta = pd.DataFrame({"original_row": [1]}, index=["first"])
        found = cross_album_fingerprints(original, new, meta)
        self.assertEqual(len(found), 1)
        self.assertEqual(found.iloc[0].other_original_row, 2)
        self.assertIn("do not automatically", found.iloc[0].action)
        new.loc["first", "tempo"] += 1e-4
        self.assertTrue(cross_album_fingerprints(original, new, meta).empty)

    def test_saved_metric_tampering_and_source_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "data.csv"
            values = {k: features("one")[k] for k in FEATURES}
            write_csv(original, FIELDS, [{**metadata(album=f"Album {i}"), **values} for i in range(3)])
            compare_dataset(original, output_dir=root / "comparison", sample_size=None, client=FakeClient())
            load_validated(root / "comparison")
            path = root / "comparison/feature_comparison.csv"
            table = pd.read_csv(path)
            table.loc[0, "mae"] = .99
            table.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Exported comparison metric mismatch"):
                load_validated(root / "comparison")
            original.write_text(original.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "source-file hash"):
                load_validated(root / "comparison")


if __name__ == "__main__":
    unittest.main()
