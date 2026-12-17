# objectively-reviewed

An extension of "Objectively Reviewed", the ICWSM 2020 dataset paper. This
project combines Pitchfork album reviews with album metadata and Spotify audio
features to explore relationships between review language, critical scores,
and musical characteristics.

[main_notebook.ipynb](main_notebook.ipynb) is the main entry point. It prepares
the historical dataset, explores review language and audio features, compares
prediction models, and examines changes in recent Pitchfork reviews.

## Notebook workflow

Run the notebook from top to bottom:

| Section | What it does |
| --- | --- |
| 0. Setup and configuration | Defines repository paths, output locations, and cleaning settings. |
| 1. Clean metadata and audio features | Reads `data.csv`, normalizes text, handles missing values and duplicates, checks audio features, and exports cleaned metadata. |
| 2. Extract review text | Parses saved HTML, identifies reviews, excludes duplicate groups, and builds the review-text CSV using functions defined in the notebook. |
| 3. Merge metadata and review text | Matches artist, album, and date, requires author and score agreement, and reports unmatched or discarded rows using functions defined in the notebook. |
| 4. Validate outputs | Checks row accounting and source-ID uniqueness, and summarizes the generated datasets. |
| 5. Descriptive and exploratory statistics | Examines missingness, audio-feature distributions and correlations, text lengths, vocabulary, genre differences, and review scores. |
| 6. NLP model comparison | Compares TF-IDF + Ridge and ElasticNet with a training-mean baseline on an 80/20 held-out split, tunes TF-IDF/Ridge with training-only cross-validation, and compares genre-only and text-plus-genre models. |
| Optional: collect recent reviews | Calls the Pitchfork collection helpers with configurable author selection and publication cutoff; collection code is commented out by default. |
| 7. Recent reviews | Compares historical and recent writing patterns, author-balanced style measures, vocabulary, and historical score-model transfer. No verified AI-use labels or recent audio features are available. |
| Reviewer diagnostics | Examines historical Ridge prediction errors, R², and bias by reviewer and target. |

The notebook contains its own historical extraction and merge implementation.
The modelling and recent-review sections use
[preliminary_results.py](scripts/preliminary_results.py),
[nlp_improvements.py](scripts/nlp_improvements.py), and
[review_authorship_analysis.py](scripts/review_authorship_analysis.py).
Keep these helpers in `scripts/`; no separate script execution is required for
the default notebook workflow.

## Setup

Keep the repository structure intact, including:

- `data.csv`: source album metadata, scores, and audio features.
- `pitchfork-scrape/raw-html/`: saved Pitchfork review pages.
- `scripts/`: modelling, recent-review analysis, and optional collection helpers.
- `modern_data/reviews_2023.csv` and `modern_data/reviews_2024_present.csv`:
  supplied recent reviews, required by section 7.

The default workflow uses these local inputs without API credentials or a new
scrape. The recent snapshot covers 2023 and January 1, 2024–November 13, 2026;
the `2024_present` filename does not update automatically. Neither `notebooks/`
nor `figures-and-statistics/` is required to run the main notebook.

From the repository root, create and activate a Python 3 environment, then
install the dependencies pinned in [requirements.txt](requirements.txt):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.
The requirements include NumPy and pandas for data preparation, Matplotlib and
Seaborn for plots, scikit-learn for text features and regression, and Jupyter
and IPython for notebook execution.

## Execute the notebook

Open the repository root in VS Code and select the environment where you
installed the requirements, or launch JupyterLab from the activated environment
in the repository root:

```bash
jupyter lab main_notebook.ipynb
```

1. Review **0. Setup and configuration**, including `HTML_INPUTS`,
   `OUTPUTS_DIR`, and the cleaning settings. The notebook locates the repository
   using `data.csv` and `scripts/` as markers. Start the kernel in the repository
   root so the initial helper imports work; `REPO_ROOT_OVERRIDE` is available
   for explicit path configuration.
2. Check section 7's `MODERN_DATA_DIR`, which defaults to `REPO_ROOT / "modern_data"`.
   Leave the optional collection cells commented out to use the supplied reviews.
3. Restart the kernel and run all cells in order. Wait for extraction and
   merging to finish before continuing to the analysis; parsing the complete
   HTML collection can take several minutes.
4. Review the validation summaries and merge exclusions, then inspect the
   plots and held-out model results displayed in the notebook. The NLP section
   reports R², MAE, RMSE, and selected positive and negative word coefficients.
   Written results describe the supplied data and saved run; recheck them
   against the new results after changing inputs or settings.

After changing paths or cleaning settings, restart the kernel and rerun the
workflow so later sections use the updated results.

## Generated files

By default, generated files are saved under `outputs/`. Changing `OUTPUTS_DIR`
in the setup cell redirects generated outputs. Section 7's `MODERN_DATA_DIR`
separately controls recent-review inputs; changing `OUTPUTS_DIR` does not move
those files.

| Path | Contents |
| --- | --- |
| `outputs/data_clean.csv` | Cleaned metadata, audio features, helper fields, and quality flags. |
| `outputs/data_cleaning/log_df.csv` | Cleaning actions and affected counts. |
| `outputs/text_reviews/` | Extracted description and review text, named by source ID. |
| `outputs/review_text.csv` | Review identity fields, descriptions, and review bodies. |
| `outputs/extracting_text/` | HTML/text manifest, duplicate report, missing-description list, and skipped-page log. |
| `outputs/full_review.csv` | Validated merged dataset used by the exploratory and NLP sections. |
| `outputs/missed_on_merge/` | Unresolved metadata and text rows, with `merge_reason`. |
| `outputs/discarded_on_merge/` | Excluded metadata and text rows, with `discard_reason`. |
| `outputs/pitchfork_collection/` | Optional live collection: recent review/metadata CSVs, author counts, collection audits, and HTML caches. |

The merged dataset contains the matched subset of cleaned metadata plus
`source_id`, `description`, and `review`. Plots, model metrics, and selected
coefficients are displayed in the notebook.

Rerunning the workflow replaces generated CSVs and reports. Before replacing
the extracted text directory, extraction archives the previous files under
`outputs/previous_text_reviews_*/text_reviews/`. Source inputs are preserved.

To collect replacement recent data, follow the notebook's optional collection
section or the [Pitchfork collection guide](scripts/pitchfork_collection/README.md).
Collection requires network access and can take a long time. Check its summary
and failures, then copy the generated `reviews_2023.csv` and
`reviews_2024_present.csv` into `modern_data/`, or update `MODERN_DATA_DIR`.
For different filenames, rename the files or update `RECENT_REVIEW_FILES` in
`scripts/review_authorship_analysis.py`. Collection does not automatically replace
the supplied recent inputs.

See [scripts/README.md](scripts/README.md) for the separate extraction and merge
command-line helpers. [ReccoBeats enrichment and source-agreement analysis](scripts/reccobeats_features/README.md)
are separate workflows from the notebook's recent-review comparison.
