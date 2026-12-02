"""Offline diagnostics and figures for an existing ReccoBeats comparison.

Uses NumPy, pandas, SciPy, Matplotlib and scikit-learn from requirements.txt.
Never recollects, overwrites comparison inputs, or applies a production correction.
"""

import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import random
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor, LinearRegression

from .compare import DEFAULT_OUTPUT, agreement_metrics
from .enrich import FEATURES, METADATA, normalize, source_id


CONTINUOUS = [name for name in FEATURES if name != "key"]
# Review priorities, not scientific equivalence margins. Key is deliberately excluded.
REVIEW_BANDS = {name: 0.05 for name in CONTINUOUS}
REVIEW_BANDS.update(loudness=1.0, tempo=5.0)
MODELS = ["identity", "bias_only", "linear", "huber", "isotonic"]
MODEL_LABELS = {"identity": "Unchanged", "bias_only": "Offset", "linear": "Linear",
                "huber": "Robust linear", "isotonic": "Monotonic"}


def grouped_split(artists, seed=2026):
    """60/20/20% of normalized credited-artist groups, not individual rows."""
    keys = [normalize(value) for value in artists]
    groups = sorted(set(keys))
    if len(groups) < 10:
        raise ValueError("At least ten credited-artist groups are required for calibration diagnostics")
    random.Random(seed).shuffle(groups)
    first, second = int(0.6 * len(groups)), int(0.8 * len(groups))
    labels = {g: "train" if i < first else "validation" if i < second else "test" for i, g in enumerate(groups)}
    return np.array([labels[g] for g in keys])


def clip_prediction(feature, values):
    if feature in REVIEW_BANDS and feature not in {"tempo", "loudness"}:
        return np.clip(values, 0, 1)
    return np.maximum(values, 0) if feature == "tempo" else values


def calibration_experiment(original, reconstructed, artists, seed=2026):
    """Fit train-only mappings ReccoBeats -> legacy; report validation and test.

    No output is promoted to a production correction. Identity remains the
    default; a candidate needs >=1% validation MAE improvement to be shortlisted.
    """
    split = grouped_split(artists, seed)
    train = split == "train"
    results, parameters, selections = [], {}, []
    for feature in CONTINUOUS:
        x, y = reconstructed[feature].to_numpy(), original[feature].to_numpy()
        center, scale = float(x[train].mean()), float(x[train].std()) or 1.0
        z = ((x - center) / scale).reshape(-1, 1)
        linear = LinearRegression().fit(z[train], y[train])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            robust = HuberRegressor(max_iter=2000, tol=1e-8).fit(z[train], y[train])
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        monotonic = IsotonicRegression(out_of_bounds="clip").fit(x[train], y[train])
        offset = float(np.mean(y[train] - x[train]))
        predictions = {"identity": x, "bias_only": x + offset,
                       "linear": linear.predict(z), "huber": robust.predict(z),
                       "isotonic": monotonic.predict(x)}
        parameters[feature] = {"offset": offset, "linear_slope": float(linear.coef_[0] / scale),
                               "linear_intercept": float(linear.intercept_ - linear.coef_[0] * center / scale),
                               "huber_slope": float(robust.coef_[0] / scale),
                               "huber_intercept": float(robust.intercept_ - robust.coef_[0] * center / scale),
                               "huber_converged": converged,
                               "isotonic_x": monotonic.X_thresholds_.tolist(), "isotonic_y": monotonic.y_thresholds_.tolist()}
        validation_scores = {}
        for model, prediction in predictions.items():
            prediction = clip_prediction(feature, prediction)
            for partition in ["validation", "test"]:
                mask = split == partition
                delta = prediction[mask] - y[mask]
                result = {"feature": feature, "model": model, "partition": partition,
                          "n": int(mask.sum()), "mae": float(np.mean(np.abs(delta))),
                          "rmse": float(np.sqrt(np.mean(delta ** 2))), "bias": float(np.mean(delta)),
                          "median_absolute_error": float(np.median(np.abs(delta))),
                          "p95_absolute_error": float(np.quantile(np.abs(delta), 0.95))}
                results.append(result)
                if partition == "validation":
                    validation_scores[model] = result["mae"] if model != "huber" or converged else float("inf")
        best = min(validation_scores, key=validation_scores.get)
        raw = validation_scores["identity"]
        improvement = (raw - validation_scores[best]) / raw if raw else 0.0
        shortlisted = best if improvement >= 0.01 else "identity"
        selections.append({"feature": feature, "validation_best": best, "shortlisted_model": shortlisted,
                           "validation_mae_improvement_fraction": improvement,
                           "status": "exploratory_only_requires_independent_validation"})
    return pd.DataFrame(results), parameters, pd.DataFrame(selections), split


def cross_album_fingerprints(original_rows, reconstructed, metadata, tolerance=1e-6):
    """Find exact ten-feature vectors attached to a different original identity.

    These are review leads, not authority to move labels or choose album editions.
    """
    values = original_rows[FEATURES].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(values).all(axis=1)
    for feature in FEATURES:
        if feature == "key":
            valid &= values[feature].between(0, 11)
        elif feature == "tempo":
            valid &= values[feature].ge(0)
        elif feature != "loudness":
            valid &= values[feature].between(0, 1)
    subset = values[valid]
    tree = cKDTree(subset.to_numpy())
    hits = tree.query_ball_point(reconstructed[FEATURES].to_numpy(), r=tolerance, p=np.inf)
    found = []
    for sid, neighbours in zip(reconstructed.index, hits):
        row_number = int(metadata.loc[sid, "original_row"])
        own = values.loc[row_number]
        if np.max(np.abs(own.to_numpy() - reconstructed.loc[sid, FEATURES].to_numpy())) <= tolerance:
            continue
        for neighbour in neighbours:
            other_number = subset.index[neighbour]
            other = original_rows.loc[other_number]
            this = original_rows.loc[row_number]
            identity = lambda r: (normalize(r["artist"]), normalize(r["album"]), str(r["releaseyear"])[:4])
            if identity(other) == identity(this):
                continue
            found.append({"source_id": sid, "original_row": row_number, "artist": this["artist"], "album": this["album"],
                          "other_original_row": int(other_number), "other_artist": other["artist"], "other_album": other["album"],
                          "max_absolute_difference": float(np.max(np.abs(subset.loc[other_number].to_numpy() - reconstructed.loc[sid, FEATURES].to_numpy()))),
                          "action": "Verify both album identities and track lists; do not automatically transfer labels."})
    return pd.DataFrame(found, columns=["source_id", "original_row", "artist", "album", "other_original_row", "other_artist",
                                        "other_album", "max_absolute_difference", "action"])


def load_validated(comparison_dir):
    """Verify row lineage and independently recompute the existing metrics."""
    folder = Path(comparison_dir).resolve()
    summary = json.loads((folder / "comparison_summary.json").read_text())
    source = Path(summary["input"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != summary["input_sha256"]:
        raise ValueError("Original input no longer matches the comparison's source-file hash")
    original_rows = pd.read_csv(source, dtype=str, keep_default_na=False)
    original_rows.index = pd.RangeIndex(1, len(original_rows) + 1, name="original_row")
    manifest = pd.read_csv(folder / "sample_manifest.csv", dtype=str, keep_default_na=False)
    manifest["original_row"] = pd.to_numeric(manifest["original_row"])
    if manifest.source_id.duplicated().any() or manifest.original_row.duplicated().any():
        raise ValueError("Sample manifest has duplicate identifiers")
    selected = original_rows.loc[manifest.original_row].copy()
    expected_ids = [source_id(row) for row in selected[METADATA].to_dict("records")]
    if expected_ids != manifest.source_id.tolist():
        raise ValueError("Manifest identifiers do not agree with original row metadata")
    metadata = selected.reset_index().set_index(pd.Index(expected_ids, name="source_id"))
    audit = pd.read_csv(folder / "album_audit.csv", dtype=str, keep_default_na=False)
    if audit.source_id.duplicated().any() or set(audit.source_id) != set(expected_ids):
        raise ValueError("Album audit does not account for the sample exactly once")
    audit = audit.set_index("source_id").loc[metadata.index]
    paired = pd.read_csv(folder / "paired_features.csv", dtype=str, keep_default_na=False)
    if paired.duplicated(["source_id", "feature"]).any() or len(paired) != len(metadata) * len(FEATURES):
        raise ValueError("Paired-feature rows are incomplete or duplicated")
    if set(paired.source_id) != set(expected_ids) or set(paired.feature) != set(FEATURES):
        raise ValueError("Paired-feature identifiers do not match the sample")
    old = paired.pivot(index="source_id", columns="feature", values="original")[FEATURES].apply(pd.to_numeric, errors="coerce").loc[metadata.index]
    expected_values = metadata[FEATURES].apply(pd.to_numeric, errors="coerce")
    if not np.allclose(old, expected_values, equal_nan=True, rtol=0, atol=1e-10):
        raise ValueError("Original values in paired output differ from the source dataset")
    reconstructed = pd.read_csv(folder / "data_original_sample.csv", dtype=str, keep_default_na=False)
    reconstructed["source_id"] = [source_id(row) for row in reconstructed[METADATA].to_dict("records")]
    if reconstructed.source_id.duplicated().any() or set(reconstructed.source_id) != set(expected_ids):
        raise ValueError("Reconstruction identifiers do not match the sample")
    reconstructed = reconstructed.set_index("source_id").loc[metadata.index, FEATURES].apply(pd.to_numeric, errors="coerce")
    raw_new = paired.pivot(index="source_id", columns="feature", values="reccobeats")[FEATURES].apply(pd.to_numeric, errors="coerce").loc[metadata.index]
    if not np.allclose(raw_new, reconstructed, equal_nan=True, rtol=0, atol=1e-10):
        raise ValueError("Paired values do not match the reconstructed CSV")
    usable = paired[paired.exclusion == ""].copy()
    observed = {row["feature"]: row for row in summary["metrics"]}
    exported = pd.read_csv(folder / "feature_comparison.csv", keep_default_na=False).set_index("feature")
    if set(exported.index) != set(FEATURES) or not exported.index.is_unique:
        raise ValueError("Feature metric CSV has missing or duplicate features")
    for feature in FEATURES:
        part = usable[usable.feature == feature]
        pairs = list(zip(pd.to_numeric(part.original), pd.to_numeric(part.reccobeats)))
        check = agreement_metrics(feature, pairs)
        if len(pairs) != observed[feature]["n_pairs"]:
            raise ValueError(f"Pair count mismatch for {feature}")
        if int(exported.loc[feature, "n_pairs"]) != len(pairs):
            raise ValueError(f"Exported pair count mismatch for {feature}")
        for name in ["mae", "rmse", "bias", "pearson_r", "concordance_ccc"]:
            if check[name] == "" and observed[feature][name] == "":
                continue
            if not np.isclose(check[name], observed[feature][name], atol=1e-9, rtol=1e-9):
                raise ValueError(f"Existing comparison metric mismatch: {feature}/{name}")
            if not np.isclose(float(exported.loc[feature, name]), check[name], atol=1e-9, rtol=1e-9):
                raise ValueError(f"Exported comparison metric mismatch: {feature}/{name}")
    return summary, original_rows, metadata, audit, old, reconstructed, usable


def save_csv(frame, path):
    frame.to_csv(path, index=False, float_format="%.12g")


def create_figures(output, metadata, audit, old, new, metrics, cohorts, calibration, coverage):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pitchfork-reccobeats-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})
    blue, orange, teal, red = "#315a86", "#d98b2b", "#298577", "#b64e4e"
    paths = []

    def save(fig, stem):
        fig.savefig(output / f"{stem}.png", dpi=170, bbox_inches="tight")
        fig.savefig(output / f"{stem}.svg", bbox_inches="tight")
        plt.close(fig)
        paths.append(f"{stem}.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
    counts = audit.status.value_counts().sort_values()
    axes[0].barh(counts.index, counts.values, color=[teal if s == "complete" else blue for s in counts.index])
    for i, n in enumerate(counts.values):
        axes[0].text(n + max(counts.values) * .015, i, f"{n:,}", va="center")
    axes[0].set_xlim(0, max(counts.values) * 1.22)
    axes[0].set_title("Collection outcomes: all eligible albums")
    axes[0].set_xlabel("Albums")
    names = ["All ten within rounding", "Additional albums within bands\n(nine continuous features)", "Outside review bands"]
    values = [cohorts["rounding_equivalent_all_ten"], cohorts["within_bands_not_rounding"], cohorts["outside_review_bands"]]
    axes[1].barh(names[::-1], values[::-1], color=[red, orange, teal])
    for i, n in enumerate(values[::-1]):
        axes[1].text(n + max(values) * .02, i, f"{n:,} ({n / len(old):.1%})", va="center")
    axes[1].set_xlim(0, max(values) * 1.42)
    axes[1].set_title(f"Usable pairs only: {len(old):,} albums")
    axes[1].set_xlabel("Albums")
    fig.suptitle("Coverage and numerical agreement are separate questions", fontsize=15)
    fig.supxlabel("Review bands: ±0.05 on 0–1 features, ±1 dB loudness, ±5 BPM tempo; illustrative, not acceptance criteria.", fontsize=9)
    save(fig, "01_coverage")

    for kind in ["scatter", "differences"]:
        fig, axes = plt.subplots(3, 3, figsize=(14, 12), layout="constrained")
        for ax, feature in zip(axes.flat, CONTINUOUS):
            x, y = old[feature].to_numpy(), new[feature].to_numpy()
            stat = metrics.set_index("feature").loc[feature]
            if kind == "scatter":
                lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
                ax.hexbin(x, y, gridsize=42, mincnt=1, cmap="Blues", norm=LogNorm(vmin=1, vmax=max(2, len(x))))
                ax.plot([lo, hi], [lo, hi], color=orange, ls="--", lw=1.4)
                ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
                ax.set_xlabel("Original"); ax.set_ylabel("ReccoBeats")
                ax.set_title(f"{feature}  |  CCC {stat.concordance_ccc:.3f}")
            else:
                mean, delta = (x + y) / 2, y - x
                ax.hexbin(mean, delta, gridsize=42, mincnt=1, cmap="Blues", norm=LogNorm(vmin=1, vmax=max(2, len(x))))
                ax.axhline(0, color="0.45", lw=1)
                ax.axhline(delta.mean(), color=red, lw=1.2)
                for limit in np.quantile(delta, [.025, .975]):
                    ax.axhline(limit, color=orange, ls="--", lw=1)
                ax.set_xlabel("Mean of the two sources"); ax.set_ylabel("ReccoBeats − original")
                ax.set_title(f"{feature}  |  bias {delta.mean():.3g}")
        title = "Source agreement: orange line is numerical equality" if kind == "scatter" else "Difference versus magnitude: heavy tails and local disagreement"
        fig.suptitle(title, fontsize=16)
        caption = f"All {len(old):,} usable albums; darker hexagons contain more albums (log count). Key excluded." if kind == "scatter" else "Red: mean difference. Orange: empirical 2.5th/97.5th percentiles, not confidence intervals. All observations retained."
        fig.supxlabel(caption, fontsize=10)
        save(fig, "02_source_agreement" if kind == "scatter" else "03_difference_patterns")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    errors = (new - old).abs()
    palette = plt.get_cmap("tab10")
    for i, feature in enumerate(CONTINUOUS):
        values = np.maximum(np.sort(errors[feature].to_numpy() / REVIEW_BANDS[feature]), 1e-8)
        axes[0].step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=feature, color=palette(i))
    axes[0].set_xscale("log"); axes[0].axvline(1, color="0.3", ls="--")
    axes[0].set_xlabel("Absolute error / illustrative review band (log scale)")
    axes[0].set_ylabel("Fraction of paired albums at or below error")
    axes[0].set_title("Many near-exact values, followed by a long tail")
    axes[0].legend(fontsize=8, loc="lower right")
    shares = metrics.set_index("feature").loc[CONTINUOUS, "top_decile_squared_error_share"].sort_values()
    axes[1].barh(shares.index, shares.values * 100, color=blue)
    axes[1].set_xlim(0, 108)
    for i, value in enumerate(shares.values):
        axes[1].text(value * 100 + .8, i, f"{value:.1%}", va="center")
    axes[1].set_xlabel("Share of squared error from largest 10% of errors (%)")
    axes[1].set_title("Outlying differences dominate overall RMSE")
    fig.suptitle("Error concentration matters more than the small average offsets", fontsize=15)
    save(fig, "04_error_concentration")

    fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
    test = calibration[calibration.partition == "test"].pivot(index="feature", columns="model", values="mae").loc[CONTINUOUS]
    ratios = test.div(test.identity, axis=0)
    colors = [blue, orange, teal, red]
    ybase = np.arange(len(CONTINUOUS))
    for i, model in enumerate(MODELS[1:]):
        ax.barh(ybase + (i - 1.5) * .18, ratios[model], height=.17, label=MODEL_LABELS[model], color=colors[i])
    ax.axvline(1, color="0.25", ls="--", label="Unchanged ReccoBeats")
    ax.set_yticks(ybase, CONTINUOUS); ax.invert_yaxis()
    ax.set_xlabel("Held-out MAE / unchanged ReccoBeats MAE (below 1 is better)")
    ax.set_title(f"Do global corrections help? Test albums from unseen credited-artist groups (n={int(calibration[calibration.partition == 'test'].iloc[0]['n']):,})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, fontsize=9)
    fig.supxlabel("Mappings fit on training albums only. Validation scores are reported separately. This is an exploratory transfer test, not a production correction.", fontsize=9)
    save(fig, "05_calibration_holdout")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    byyear, bygenre = coverage
    for ax, table, label in [(axes[0], byyear, "Release period"), (axes[1], bygenre.head(10), "Genre credit")]:
        table = table.iloc[::-1]
        ax.barh(table.group, table.usable_fraction * 100, color=blue)
        for i, row in enumerate(table.itertuples()):
            ax.text(row.usable_fraction * 100 + .5, i, f"{row.usable_fraction:.1%}  ({row.usable:,}/{row.eligible:,})", va="center", fontsize=9)
        ax.set_xlim(0, max(40, table.usable_fraction.max() * 100 + 20))
        ax.set_xlabel("Eligible albums with usable comparisons (%)")
        ax.set_title(label)
    fig.suptitle("The paired subset does not cover the whole historical collection", fontsize=15)
    fig.supxlabel("Denominators are eligible sampled identities; genre panel shows the ten largest raw genre-credit groups.", fontsize=9)
    save(fig, "06_coverage_by_group")
    return paths


def coverage_table(metadata, usable_ids, exact_ids, group):
    frame = pd.DataFrame({"group": group, "usable": metadata.index.isin(usable_ids), "rounding": metadata.index.isin(exact_ids)})
    result = frame.groupby("group", dropna=False).agg(eligible=("usable", "size"), usable=("usable", "sum"), rounding=("rounding", "sum")).reset_index()
    result["usable_fraction"] = result.usable / result.eligible
    result["rounding_fraction_of_usable"] = result.rounding / result.usable.replace(0, np.nan)
    return result


def write_report(output, info, metrics, selections, fingerprints, figures):
    counts, cohorts = info["counts"], info["cohorts"]
    display = metrics[["feature", "n_pairs", "mae", "bias", "p95_absolute_error", "concordance_ccc", "fraction_within_1e_6"]].copy()
    display.columns = ["Feature", "Pairs", "MAE", "Bias (RB − original)", "95th percentile |error|", "CCC", "Within 0.000001"]
    display["Within 0.000001"] = display["Within 0.000001"].map(lambda v: f"{v:.1%}")
    metrics_html = display.to_html(index=False, border=0, float_format=lambda v: f"{v:.4g}")
    selected = selections[selections.shortlisted_model != "identity"]
    calibration_text = ("No correction cleared the minimum 1% validation-MAE improvement for any feature. Keep unchanged values as the default." if selected.empty
                        else "Exploratory validation shortlisted: " + ", ".join(f"{r.feature}: {r.shortlisted_model}" for r in selected.itertuples()) + ". These require independent identity-checked validation before use.")
    panels = []
    captions = ["Matching coverage and diagnostic cohorts. Review bands are illustrative, not scientific acceptance limits.",
                "Numerical equality lies on the orange diagonal. Dense exact matches coexist with substantial off-diagonal errors.",
                "Difference plots retain extreme observations. Empirical intervals avoid assuming normally distributed differences.",
                "The median can be almost zero while a minority of large errors dominates RMSE.",
                "Held-out calibration: a ratio above one means that a proposed correction increases absolute error.",
                "Matching coverage differs by release period and genre; matched-subset results do not establish performance on the rest."]
    for filename, caption in zip(figures, captions):
        encoded = base64.b64encode((output / filename).read_bytes()).decode()
        panels.append(f'<figure><img src="data:image/png;base64,{encoded}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)} <a href="{filename.replace(".png", ".svg")}">SVG</a></figcaption></figure>')
    fingerprint_note = ("No exact cross-album feature-vector collisions were found." if fingerprints.empty else
                        f"{len(fingerprints):,} reconstructed vector(s) exactly match all ten original features of another album identity. See cross_album_fingerprints.csv. This is a review lead; it does not identify which source is wrong.")
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReccoBeats versus historical audio features</title><style>
body{{font:16px/1.6 system-ui,sans-serif;color:#24334a;background:#f4f6f9;margin:0}}main{{max-width:1180px;margin:auto;padding:32px}}
h1,h2,h3{{line-height:1.25}}h1{{font-size:32px}}section,figure,.cards{{background:white;border-radius:12px;padding:24px;margin:22px 0}}
.cards{{display:flex;gap:30px;flex-wrap:wrap}}.card strong{{display:block;font-size:30px;color:#315a86}}img{{max-width:100%;height:auto}}figure{{margin:24px 0}}figcaption{{font-size:14px;color:#536176}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:9px;text-align:right;border-bottom:1px solid #e3e8ef}}td:first-child,th:first-child{{text-align:left}}.scroll{{overflow-x:auto}}a{{color:#245c98}}code{{background:#eef2f6;padding:2px 5px}}li{{margin:10px 0}}.note{{border-left:4px solid #d98b2b;padding-left:18px}}small{{color:#536176}}
</style><main><h1>How closely does ReccoBeats reproduce the original features?</h1>
<p><strong>There is a large group of numerical matches and a smaller group of substantial discrepancies. A single global adjustment is not supported as a general solution.</strong></p>
<div class="cards"><div class="card"><strong>{counts['eligible']:,}</strong>eligible album identities</div><div class="card"><strong>{counts['usable']:,} ({counts['usable']/counts['eligible']:.1%})</strong>usable paired albums</div><div class="card"><strong>{cohorts['rounding_equivalent_all_ten']:,} ({cohorts['rounding_equivalent_all_ten']/counts['usable']:.1%})</strong>all ten features match within 0.000001</div></div>
<section><h2>What the variation means</h2><p>Feature-wise median absolute errors are near rounding precision, but mean errors are much larger. These are mixed error patterns rather than a uniform provider offset. Exact agreement alone does not prove a shared algorithm, and discrepancies do not establish which source is correct.</p>
<p>The API completed {counts['collection_statuses'].get('complete', 0):,} reconstructions; {counts['completed_with_invalid_reference']:,} lack a valid original reference for all ten features and are excluded from the complete-pair plots.</p>
<p class="note">The historical CSV has no album IDs, track IDs or edition lists. An exact title/artist/year match in the current catalog does not prove it reproduces the historical edition. Only the matched subset is measured here.</p>
<div class="scroll">{metrics_html}</div><p>MAE is mean absolute error; CCC is concordance. Loudness is in dB, tempo in BPM, seven continuous features in 0–1 units. Key is a legacy mean of category codes and is diagnostic only.</p>
<p>Among usable pairs, {cohorts['within_bands_not_rounding']:,} additional albums are within all nine illustrative review bands, while {cohorts['outside_review_bands']:,} exceed at least one. Those bands prioritize inspection; they do not certify comparability.</p></section>
{''.join(panels)}
<section><h2>Can calibration reconcile the sources?</h2><p>{html.escape(calibration_text)}</p>
<p>Offsets, ordinary linear, robust linear and monotonic mappings were fitted from reconstructed values to original values on training albums. Normalized credited-artist groups were split 60/20/20%; artists with the same normalized credit never cross partitions. Actual album counts: {html.escape(str(info['split_counts']))}. This is exploratory, with no production transformation applied. Joint credits can still share individual musicians across groups.</p>
<p>Choosing editions or discarding difficult pairs based on their feature agreement would bias the evaluation. Source-wide quantile matching or separate normalization can hide distribution differences without repairing individual albums. A learned mapping also cannot recreate lost track identities.</p></section>
<section><h2>A practical reconciliation plan</h2><ol>
<li><strong>Resolve identity and coverage first.</strong> Start with matching_review_queue.csv: ambiguous editions, truncated searches and year differences. Verify album/edition IDs, artist credits, track titles, track counts and remaster/live/deluxe status independently of the measured features. Make explicit overrides only after identity review. Retry transient API errors and incomplete track lists separately; preserve the current baseline.</li>
<li><strong>Review the large disagreements.</strong> album_review_queue.csv ranks differences using illustrative feature bands. Inspect a stratified sample of large-error and near-exact pairs, retaining both. Check whether the historical values were assigned to a different release, whether track counts differ, or whether the modern catalog contains changed recordings. {html.escape(fingerprint_note)}</li>
<li><strong>Use consistent aggregation.</strong> Compare the same recordings and edition with an unweighted mean over a complete, explicitly logged track list. Missing features stay missing. Do not substitute zero, silently average partial tracks, or mechanically halve/double album-average tempo.</li>
<li><strong>Prefer one provider for model targets.</strong> If practical, rebuild the historical training labels and the modern evaluation labels with ReccoBeats under the same aggregation rules. Keep historical Spotify values as a separate reference. Where recollection fails, preserve missingness and provider provenance rather than silently mixing label sources.</li>
<li><strong>Test calibration only after review.</strong> If the target must remain the original scale, define acceptable per-feature errors for the downstream model, then fit mappings only to identity-checked training pairs. Select on validation artists; evaluate on untouched artists and a more recent release-period holdout. Preserve an unchanged baseline and require meaningful MAE/tail-error gains without unacceptable regressions. No mapping here is established for 2023 or later albums.</li>
<li><strong>Validate the intended prediction task.</strong> Compare the notebook model on unchanged, consistently recollected and any independently validated calibrated targets. Log provider, album/track IDs, retrieval date, track coverage, match method and calibration version in sidecar metadata. Exclude the arithmetic key mean from continuous-target reconciliation.</li>
</ol></section>
<section><h2>Files and reproducibility</h2><p>Generated entirely from saved outputs; no API calls. Comparison inputs remain unchanged. Run <code>python -m scripts.reccobeats_features.analyze</code> in the environment containing the pinned requirements. All figures are available as PNG and SVG.</p>
<p><a href="feature_diagnostics.csv">Feature diagnostics</a> · <a href="album_review_queue.csv">Album review queue</a> · <a href="matching_review_queue.csv">Matching queue</a> · <a href="calibration_test.csv">Held-out calibration</a> · <a href="analysis_summary.json">Provenance and integrity checks</a></p>
<p>Methods: <a href="https://www-users.york.ac.uk/~mb55/meas/ba.htm">Bland &amp; Altman on agreement versus correlation</a>; <a href="https://scikit-learn.org/stable/common_pitfalls.html#data-leakage">scikit-learn on training-only transformations and leakage</a>.</p>
<small>Generated {html.escape(info['created_at_utc'])}. The original CSV is the comparison reference, not an established ground truth.</small></section></main></html>'''
    (output / "report.html").write_text(document, encoding="utf-8")


def analyze_comparison(comparison_dir=DEFAULT_OUTPUT, *, output_dir=None, seed=2026):
    folder = Path(comparison_dir).resolve()
    output = Path(output_dir).resolve() if output_dir else folder / "analysis"
    if output == folder or output in folder.parents:
        raise ValueError("Analysis must use a separate directory, not overwrite the comparison directory")
    source_files = ["comparison_summary.json", "feature_comparison.csv", "paired_features.csv", "album_audit.csv", "sample_manifest.csv", "data_original_sample.csv"]
    hashes = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in source_files}
    summary, original_rows, metadata, audit, old, reconstructed, usable = load_validated(folder)
    complete_ids = usable.groupby("source_id").size().loc[lambda s: s == len(FEATURES)].index
    if len(complete_ids) < 30:
        raise ValueError("At least 30 albums with all ten valid pairs are required for this analysis")
    x, y = old.loc[complete_ids], reconstructed.loc[complete_ids]
    delta, error = y - x, (y - x).abs()
    exact = error.le(1e-6).all(axis=1)
    bands = error[CONTINUOUS].div(pd.Series(REVIEW_BANDS))
    within = bands.le(1).all(axis=1)
    cohorts = {"rounding_equivalent_all_ten": int(exact.sum()), "within_bands_not_rounding": int((within & ~exact).sum()),
               "outside_review_bands": int((~within).sum())}
    metrics = []
    for feature in FEATURES:
        part = usable[usable.feature == feature]
        a, b = pd.to_numeric(part.original).to_numpy(), pd.to_numeric(part.reccobeats).to_numpy()
        d, e = b - a, np.abs(b - a)
        stat = agreement_metrics(feature, list(zip(a, b)))
        baseline = next(row for row in summary["metrics"] if row["feature"] == feature)
        stat.update(invalid_original=baseline["invalid_original"], unavailable_reccobeats=baseline["unavailable_reccobeats"])
        squares = np.sort(e ** 2)
        stat.update(p75_absolute_error=float(np.quantile(e, .75)), p90_absolute_error=float(np.quantile(e, .9)),
                    p95_absolute_error=float(np.quantile(e, .95)), p99_absolute_error=float(np.quantile(e, .99)),
                    empirical_difference_p025=float(np.quantile(d, .025)), empirical_difference_p975=float(np.quantile(d, .975)),
                    top_decile_squared_error_share=float(squares[-int(np.ceil(.1 * len(squares))):].sum() / squares.sum()) if squares.sum() else 0,
                    illustrative_review_band=REVIEW_BANDS.get(feature, ""),
                    fraction_within_review_band=float(np.mean(e <= REVIEW_BANDS[feature])) if feature in REVIEW_BANDS else "")
        metrics.append(stat)
    metrics = pd.DataFrame(metrics)
    queue = metadata.loc[complete_ids, ["original_row"] + METADATA].copy()
    queue["album_id"] = audit.loc[complete_ids, "album_id"]
    queue["rounding_equivalent_all_ten"] = exact
    queue["within_all_review_bands"] = within
    queue["features_outside_review_bands"] = bands.gt(1).sum(axis=1)
    queue["max_error_in_review_bands"] = bands.max(axis=1)
    queue["largest_scaled_difference_feature"] = bands.idxmax(axis=1)
    for feature in FEATURES:
        queue[f"original_{feature}"] = x[feature]
        queue[f"reccobeats_{feature}"] = y[feature]
        queue[f"difference_{feature}"] = delta[feature]
    queue["diagnostic_cohort"] = np.where(exact, "rounding_equivalent", np.where(within, "within_illustrative_bands", "review_large_difference"))
    queue = queue.sort_values("max_error_in_review_bands", ascending=False)
    release_year = pd.to_numeric(metadata.releaseyear, errors="coerce")
    periods = pd.cut(release_year, bins=[0, 1999, 2004, 2009, 2014, 2019, 9999],
                     labels=["Before 2000", "2000–2004", "2005–2009", "2010–2014", "2015–2019", "2020 onward"]).astype(str)
    usable_ids, exact_ids = set(complete_ids), set(complete_ids[exact])
    byyear = coverage_table(metadata, usable_ids, exact_ids, periods)
    order = {value: i for i, value in enumerate(["Before 2000", "2000–2004", "2005–2009", "2010–2014", "2015–2019", "2020 onward"])}
    byyear = byyear.sort_values("group", key=lambda s: s.map(order))
    genres = metadata.genre.str.strip().replace("", "Unknown")
    bygenre = coverage_table(metadata, usable_ids, exact_ids, genres).sort_values("eligible", ascending=False)
    fingerprints = cross_album_fingerprints(original_rows, y, metadata)
    calibration, parameters, selections, split = calibration_experiment(x, y, metadata.loc[complete_ids, "artist"], seed)
    split_manifest = metadata.loc[complete_ids, ["original_row", "artist", "album", "releaseyear"]].copy()
    split_manifest["partition"] = split
    matching = metadata[["original_row"] + METADATA].join(audit[["status", "reason", "album_id", "expected_tracks", "retrieved_tracks", "feature_counts"]])
    matching = matching.loc[~matching.index.isin(complete_ids)].copy()
    matching["next_action"] = matching.status.map({"ambiguous_match": "Verify edition and track list before override.",
        "search_incomplete": "Finish targeted catalog search; verify identity before override.", "no_match": "Review title/artist aliases and catalog availability.",
        "year_mismatch": "Verify original versus reissue/remaster release date.", "api_error": "Retry transient failure using cache; inspect failure reason.",
        "partial_features": "Retrieve missing features; retain full coverage requirement.", "incomplete_tracks": "Resolve track pagination/count; do not average partial list.",
        "complete": "Original reference is invalid; inspect missing-value markers."}).fillna("Inspect audit.")
    output.mkdir(parents=True, exist_ok=True)
    save_csv(metrics, output / "feature_diagnostics.csv")
    save_csv(queue.reset_index(), output / "album_review_queue.csv")
    save_csv(matching.reset_index(), output / "matching_review_queue.csv")
    save_csv(byyear, output / "coverage_by_release_period.csv")
    save_csv(bygenre, output / "coverage_by_genre.csv")
    save_csv(fingerprints, output / "cross_album_fingerprints.csv")
    save_csv(calibration[calibration.partition == "validation"], output / "calibration_validation.csv")
    save_csv(calibration[calibration.partition == "test"], output / "calibration_test.csv")
    save_csv(selections, output / "calibration_shortlist.csv")
    save_csv(split_manifest.reset_index(), output / "calibration_split.csv")
    (output / "calibration_parameters.json").write_text(json.dumps({"status": "exploratory_not_for_production", "parameters": parameters}, indent=2) + "\n")
    figures = create_figures(output, metadata, audit, x, y, metrics, cohorts, calibration, (byyear, bygenre))
    after = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in source_files}
    if hashes != after:
        raise ValueError("Comparison inputs changed while analysis was running")
    info = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "comparison_dir": str(folder), "source_input_sha256": summary["input_sha256"],
            "comparison_file_sha256": hashes, "input_integrity": "Source hash, row lineage, reconstruction values, and comparison metrics verified; comparison inputs unchanged.",
            "counts": {"original_rows": len(original_rows), "eligible": len(metadata), "usable": len(x),
                       "completed_with_invalid_reference": int(((audit.status == "complete") & ~audit.index.isin(complete_ids)).sum()),
                       "collection_statuses": audit.status.value_counts().to_dict()},
            "cohorts": cohorts, "review_bands": REVIEW_BANDS, "review_bands_status": "Illustrative review priorities, not established scientific acceptance margins.",
            "seed": seed, "split_counts": dict(Counter(split)), "calibration_selection_rule": "Shortlist only if validation MAE improves at least 1%; never apply a correction automatically.",
            "cross_album_fingerprint_leads": len(fingerprints), "figures": figures, "output_dir": str(output)}
    (output / "analysis_summary.json").write_text(json.dumps(info, indent=2, default=lambda v: int(v) if isinstance(v, np.integer) else str(v)) + "\n")
    write_report(output, info, metrics, selections, fingerprints, figures)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, help="Defaults to COMPARISON_DIR/analysis")
    parser.add_argument("--seed", type=int, default=2026, help="Fixes artist-group partitions for calibration")
    args = parser.parse_args(argv)
    try:
        info = analyze_comparison(args.comparison_dir, output_dir=args.output_dir, seed=args.seed)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps({"counts": info["counts"], "cohorts": info["cohorts"], "report": str(Path(info["output_dir"]) / "report.html")}, indent=2))


if __name__ == "__main__":
    main()
