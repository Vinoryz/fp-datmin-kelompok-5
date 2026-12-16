# CLAUDE.md – FP Data Mining: Deteksi Lowongan Kerja Palsu

Context for Claude. Reply to the team in **Bahasa Indonesia**.

## Assignment (FP Data Mining, ITS)
- Dataset must be unstructured or multimodal (e.g. text + tabular); text data ≥ 5,000 rows.
- Must cover every data-mining stage: EDA, preprocessing, training, testing & evaluation, result analysis.
- Each team member owns at least 1 test scenario. **Ensemble learning scenario is mandatory.**
- References: papers from the last 5 years, IEEE or ScienceDirect.
- Outputs: Streamlit deploy, report, GitHub source code, HKI (optional).
- Report sections: Pendahuluan, Tinjauan pustaka, Dataset & metodologi, Skenario pengujian, Hasil & pembahasan, Kesimpulan & saran, Daftar pustaka, Lampiran (jobdesc table + prototype screenshots).

## Dataset
- Kaggle "Real or Fake: Fake Job Posting Prediction" (EMSCAD), file `fake_job_postings.csv`.
- 17,880 rows, 18 columns, 866 fraudulent (4.8%) → heavily imbalanced; accuracy is NOT a valid metric.
- 2,093 duplicates on (title + description) → drop before splitting.
- Text cols: title, company_profile, description, requirements, benefits.
- Tabular cols: telecommuting, has_company_logo, has_questions, employment_type, required_experience, required_education, industry, function, location, salary_range, department.
- Label: fraudulent (0 real, 1 fake).
- Early findings: logo present 82% real vs 33% fake; company_profile empty 16% vs 68%; fake posts shorter (median 225 vs 355 words); high fake rate in Oil & Energy (38%), Accounting (36%), Administrative function (19%), Australia (19%).
- Initial LDA (k=8 per class): real = software/IT, project mgmt, company culture, sales, digital marketing; fake = data entry, admin/work-from-home/cash pay, oil & gas engineering (imitating Aker Solutions), customer service.
- Final topic model (`notebooks/01b_topic_modeling.ipynb`, train only): LDA, `max_df` 0.25, k=30 = highest mean c_v over 3 seeds (curve is flat, 0.54–0.57 for k=5–40; the smallest equivalent k=5 is too broad). Per-class LDA (descriptive only): real k=4, fake k=12 (work from home/quick money, admin/data entry, cash pay, oil & gas imitating Aker, customer service). LDA instead of BERTopic because the topic model is part of the baseline and refit in every fold (CPU, deterministic, light for Streamlit).

## Methodology (8 steps)
Data → EDA → Topic modeling (per class, real vs fake) → Preprocessing (dedup, cleaning, encoding, split 70/15/15 stratified) → Features (TF-IDF/embedding + tabular + topic distribution) → Training (5 scenarios) → Evaluation → Analysis (SHAP/LIME, error analysis) & Streamlit deploy.

## Shared defaults (locked on day 1; baseline v2 added topics – do not change without the team)
- Dedup on title+description, keep first. Split 70/15/15 stratified on `fraudulent`, random_state=42 → `data/train.csv`, `data/val.csv`, `data/test.csv` (keep `job_id`). 5-fold stratified folds on train → `data/folds.csv`.
- Text: concat the 5 text cols; lowercase, remove `#URL_…#`/`#EMAIL_…#`/`#PHONE_…#` placeholders and HTML, split camelCase joins.
- TF-IDF: word 1–2 gram, min_df=3, max_features=50000, sublinear_tf=True, English stopwords.
- Tabular: binary flags; one-hot employment_type, required_experience, required_education, function, industry, country from location (the last three: top 20 + Other); missing indicators for company_profile, salary_range, requirements, benefits, department; scaled text length.
- Topic (baseline v2, Dec 2026): `TopicFeatures` = CountVectorizer (min_df=5, max_df=0.25, max_features=10000, tokens `[a-z]{3,}`, English stopwords) → LDA (30 topics, batch, max_iter=20, random_state=42) on the `text` column. Fit without labels inside the pipeline (refit per fold); fits are cached on disk in `.cache/topic` (keyed by text + params, identical results).
- Model: LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).
- Tuning: validation set only, same budget per variant (≤ 10 grid combos). Test set used once at the end.
- Metrics: fraud-class F1 (primary), precision, recall, PR-AUC, MCC; threshold 0.5 for main comparison, val-tuned threshold reported separately; seeds 42, 7, 2024 (mean ± std). Choose "best" on validation F1 (tie → PR-AUC). McNemar for top models.
- Anything that learns from data (TF-IDF, scaler, SMOTE, topic model) is fit on train only.

## Output contract (required for every variant)
```
preds/{scenario}_{variant}_oof.npy   # fraud prob on train, 5-fold OOF, train.csv order
preds/{scenario}_{variant}_val.npy
preds/{scenario}_{variant}_test.npy
results/{scenario}_{variant}.csv     # one row per (seed, split, threshold_type)
```
- `results` columns: scenario, variant, baseline (`v2`), seed, split (`val`|`oof`), threshold_type (`default`=0.5 | `val_tuned`), f1, precision, recall, pr_auc, mcc, threshold. No test metrics until the final evaluation.
- A results file without the `baseline` column was made with v1 (no topics) and must be rerun; its `.npy` files are v1 too. `check_baseline()` lists such files and `compare_results` warns about them.
- `.npy` files hold the seed-42 (first seed) predictions. `preds/*.npy` **is tracked in Git** (S5 needs everyone's predictions); `features/*.csv` is not.
- Scenario code is lowercase `s1`…`s5`; baseline is `s0_baseline`. Use the exact variant names in the scenario table so S5 can find the files.

Helpers in `common.py` (defaults read from `config.yaml`):
- Data: `load_raw`, `load_split(name)`, `load_folds(train)`, `path(key)`; constants `CFG`, `ID`, `LABEL`, `TEXT_COLS`, `BASELINE`.
- Text: `clean_text`, `build_text(df, clean=True)`, `prepare(df, clean=True)` → df + `text` column (input to every pipeline).
- Features/model: `default_vectorizer(**overrides)`, `build_tabular()` (TabularFeatures transformer), `build_topic(**params)` (TopicFeatures transformer), `build_features(vectorizer=None, text=True, tabular=True, topic=True)`, `default_model(seed, **overrides)`, `default_pipeline(seed)`.
- Evaluation/output: `evaluate`, `best_threshold`, `oof_predict`, `save_preds`, `save_result`, `read_result`, `check_baseline(names=None)`, `summarize`, `compare_results(scenario)`, `run_variant(scenario, variant, make_estimator, X_tr, X_va, X_te, seeds=None)`.

## 5 scenarios (one factor changed, everything else at baseline)
| # | PIC | Changes | Variants → file names (`{scenario}_{variant}`) |
|---|---|---|---|
| S1 Text representation | Jasmine Putri Alesyah (5025231303) | text vectorizer | TF-IDF word = `s0_baseline`; BoW `s1_bow`; word 1–3 gram `s1_word13`; char n-gram `s1_char`; word+char `s1_word_char`; TF-IDF+SVD `s1_svd`; no cleaning `s1_noclean` |
| S2 Multimodal fusion + topics | Ahmad Fadhilah Mappisara (5025221195) | feature set | text only `s2_text`; tabular only `s2_tab`; text+tabular+topic = `s0_baseline`; text+tabular without topics `s2_notopic`; late fusion `s2_late` |
| S3 Imbalance | Ignatius Devon Andri Putra (5025231159) | imbalance handling | none `s3_none`; class weight = `s0_baseline`; undersampling `s3_under`; SMOTE `s3_smote`; Borderline-SMOTE `s3_bsmote`; ADASYN `s3_adasyn`; resample inside train/folds only |
| S4 Model comparison | Muhammad Aditya Handrian (5025231292) | model | NB `s4_nb`; LR = `s0_baseline`; calibrated Linear SVM `s4_svm`; BiLSTM `s4_bilstm`; DistilBERT fine-tune `s4_distilbert` |
| S5 Ensemble (mandatory) | Muhammad Davin Aulia Risky (5025231275) | combination | Stage 1: Random Forest `s5_rf`, XGBoost `s5_xgb`, soft voting `s5_vote`, stacking (OOF, LR meta) `s5_stack`, cascade SVM → XGBoost `s5_cascade`. Final stage: `s5_final_{vote,stack,cascade}` |

### How to work on a scenario
- Copy `notebooks/s_template.ipynb` → `notebooks/s{N}_{name}.ipynb`, set `SCENARIO`, one cell per variant: `make_estimator(seed)` → `run_variant(...)`, finish with `compare_results(SCENARIO)`. Never rerun notebook 00; don't change `config.yaml`/`common.py` without the team.
- Anything that learns from data goes **inside** the estimator returned by `make_estimator`, so it is refit per fold.
- Deterministic models (LR, NB, linear SVM) may use `seeds=[42]`; seeded models (RF, XGB, SMOTE, neural nets) use all 3 seeds unless the DL rule below says otherwise.
- S1: char n-gram = `FeatureUnion` of default + char_wb TF-IDF; no cleaning = `prepare(df, clean=False)`; Word2Vec trained on train folds only; SBERT is pretrained (needs `uv sync --group dl`). Tabular and topic parts stay as baseline (the topic part reads the same `text` column, so `s1_noclean` also gives LDA the uncleaned text).
- S2: name the parts explicitly: text only `build_features(tabular=False, topic=False)`, tabular only `build_features(text=False, topic=False)`, `s2_notopic` = `build_features(topic=False)`; late fusion = one model per part (text, tabular, topic), average their probabilities (OOF from each).
- S3: imblearn `Pipeline` with the sampler between `features` and `model`, and `default_model(seed, class_weight=None)`; `s3_none` = baseline with `class_weight=None`.
- S4: NB needs non-negative features (the scaled text-length column is not) — use text-only TF-IDF or MinMax-scale the tabular part, and pass balanced `sample_weight`. SVM = `CalibratedClassifierCV(LinearSVC(class_weight="balanced"))`. Non-sklearn models: wrap with `fit(X, y)` / `predict_proba(X)` on the prepared DataFrame, or write the same files yourself with `save_preds` + `save_result` (same columns).
- S5: Stage 1 uses fixed candidates on default features and reads OOF/val/test `.npy` from `preds/` (stacking meta-model trained on OOF only).

Baseline `s0` (v2) = TF-IDF (cleaned text) + tabular + topic distribution (LDA, 30 topics) → LR balanced, threshold 0.5. Every scenario changes exactly one of these and keeps the rest at baseline, so S1–S4 run in parallel without waiting on each other. Final stage: pick the best variant per scenario on val, combine, and check the combination on val against the baseline and each single best (effects may not add up; drop a component that hurts). Factors that don't apply to a model use a fixed rule, not a new search: NB uses equivalent `sample_weight`; DistilBERT/BiLSTM use their own text input (S1 n/a) and weighted loss for imbalance.

Scenario vs optimization: scenarios compare different methods with a hypothesis each; hyperparameter tuning is a separate, equal step for all variants.

## Workflow (compressed: only 2 weeks — Week 2 now, Week 3 = submission + demo)
Originally planned for 4 weeks; Week 1 was spent on setup. Foundation (split, folds, `common.py`, `config.yaml`, baseline, template) is done.
1. **Week 2 – first half:** everything in parallel. S1–S4 run their variants (classic ML first, DL last); notebooks 01/01b/02 (EDA, topic modeling, preprocessing: done); S5 Stage 1 on fixed candidates; Streamlit skeleton.
2. **Week 2 – end (hard cutoff):** all S1–S4 variants in `preds/` + `results/` and pushed. A variant not finished by then is dropped and noted as future work in the report, not waited on.
3. **Week 3 – start:** pick best per scenario on val, combine and check on val, S5 final stage, evaluate **once** on test, McNemar for top models, SHAP/LIME + error analysis.
4. **Week 3 – before submission:** report, Streamlit demo with the final model, repo cleanup, prototype screenshots, demo rehearsal.
Priority if time runs short: S5 (mandatory) and at least one variant per scenario > classic-ML variants > DL variants (BiLSTM, DistilBERT, SBERT).

## Environment
- Package manager: **uv** only (no pip/conda). Python 3.11, `.venv` at repo root.
- Add packages with `uv add`, run with `uv run`. Commit `pyproject.toml` and `uv.lock`.
- Heavy deep-learning deps (torch, transformers, bertopic) live in an optional dependency group `dl`, so members who only do classic ML don't need them.

## Git
- Main branch is `master`; it holds only finished, working work. Never commit scenario work directly to `master`.
- Before making changes, create (or switch to) a branch for that piece of work, branched from an up-to-date `master`:
  `s1`, `s2`, `s3`, `s4`, `s5` per scenario; `eda` for notebooks 01, 01b, 02 (EDA, topic modeling, preprocessing); `app` for Streamlit; `report` for report assets. Example: `git switch master && git pull && git switch -c s3`.
- A scenario branch touches only its own files: `notebooks/s{N}_…ipynb`, `preds/s{N}_*`, `results/s{N}_*`. Files shared by everyone (`common.py`, `config.yaml`, `pyproject.toml`/`uv.lock`, `CLAUDE.md`, `README.md`, notebook 00, `data/*.csv`) change only after team agreement, in their own small branch merged to `master` first; then everyone runs `git pull` / `git merge master` into their branch.
- Merge into `master` via pull request when a variant is complete (notebook runs top to bottom, `.npy` + `results/*.csv` present). Pull `master` into your branch often to pick up others' predictions (S5 needs them).
- Do not add `Co-Authored-By`, "Generated with Claude Code", or any other Claude attribution to commit messages or PR descriptions. Commits are authored by team members only.
- Do not commit or push reference PDFs (`docs/papers/*.pdf` is in `.gitignore`), and do not push unless asked.

## Repo layout
```
config.yaml  common.py
data/  features/  preds/  results/
.cache/topic/   # cached LDA fits per fold (created automatically, not committed)
notebooks/ 00_split_dan_baseline, 01_eda_topic_modeling, 01b_topic_modeling, 02_preprocessing, s_template, s1_…s5_…
app/streamlit_app.py
docs/papers/   # reference PDFs
```

## References (5 papers)
- Jobu et al. (2026), explainable cost-aware hybrid framework (TF-IDF+metadata SVM → DistilBERT cascade, dedup), Array 31, ScienceDirect → S1, S2, S5.
- Akram et al. (2024), ORF detection using deep learning (BERT/RoBERTa, 10 SMOTE variants), IEEE Access → S3, S4.
- Sun et al. (2026), multi-agent LLM approach (LLM risk score as feature for LR/RF/XGB/MLP), J. Criminal Justice 105, ScienceDirect → S5.
- Nanath & Olney (2023), crowdsourcing methods for ORF (5 ML algorithms), IJIM Data Insights 3, ScienceDirect → S4.
- Mahbub, Pardede & Kayes (2022), contextual features in Australian job industries, IEEE Access → S2.

## Status / open items
- Idea presentation deck (6 slides: Cover, Pendahuluan, Dataset, Metodologi, Skenario, Evaluasi) done; team = Kelompok 5 (S1 Jasmine, S2 Fadhil, S3 Devon, S4 Adit, S5 Davin).
- Slide note for S5 should read: built first on baseline, rerun with best config from S1–S4.
- Done: `config.yaml`, `common.py`, `notebooks/00_split_dan_baseline.ipynb`, `notebooks/s_template.ipynb`. After dedup 15,787 rows (673 fake): train 11,050 / val 2,368 / test 2,369.
- Done (branch `eda`): notebooks 01 (EDA), 01b (topic modeling), 02 (preprocessing).
- Baseline v2 (Dec 2026, branch `base-topic`): topics were added after v1 had already been shared, because the methodology presented to the lecturer puts the topic distribution in the features of every scenario. `s0_baseline` v2: val F1 0.650 @0.5 (P 0.506, R 0.911), 0.738 @tuned 0.803; PR-AUC 0.798; MCC 0.661; OOF F1 0.625, PR-AUC 0.778. v1 was val F1 0.628 @0.5, 0.740 @tuned, PR-AUC 0.800: topics raise recall at 0.5 but do not improve ranking (PR-AUC), and each fit is ~4× slower (the cache absorbs most of it). Split files unchanged (checksums verified when notebook 00 was rerun).
- Rerun needed after merging master: S3 (pushed on v1, branch `s3`), S5 Stage 1 (local branch `s5`, v1), and any S1/S2/S4 runs made before v2.
- Quick sanity checks from v1 (single fit, val, @0.5, not saved — official numbers come from `run_variant`): char n-gram F1 0.706, text only 0.759, SMOTE 0.706, calibrated SVM 0.828. Text only beating text+tabular suggests the tabular part (and now the topic part) pushes LR to over-flag at 0.5; S2 should check this with full runs.
- Streamlit app deployed at https://deteksi-lowongan-palsu-kel5.streamlit.app/ (repo: `AdityaHandrian/streamlit-deteksi-lowongan-palsu`).
- Open (team decision): cost of DL variants — full contract = 5-fold OOF × 3 seeds = 15 DistilBERT fine-tunes on a 4 GB GPU. Options: seed 42 only; OOF only if the model is used in stacking (cascade needs only val/test); run on Colab.
- Next (Week 2): merge `base-topic` into `master`; S1–S4 variants on v2; S5 Stage 1 rerun; Streamlit skeleton.