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
- Initial LDA (k=8 per class): real = software/IT, project mgmt, company culture, sales, digital marketing; fake = data entry, admin/work-from-home/cash pay, oil & gas engineering (imitating Aker Solutions), customer service. Final version: BERTopic, k chosen via coherence.

## Methodology (8 steps)
Data → EDA → Topic modeling (per class, real vs fake) → Preprocessing (dedup, cleaning, encoding, split 70/15/15 stratified) → Features (TF-IDF/embedding + tabular + topic distribution) → Training (5 scenarios) → Evaluation → Analysis (SHAP/LIME, error analysis) & Streamlit deploy.

## Shared defaults (locked on day 1 – do not change)
- Dedup on title+description, keep first. Split 70/15/15 stratified on `fraudulent`, random_state=42 → `data/train.csv`, `data/val.csv`, `data/test.csv` (keep `job_id`). 5-fold stratified folds on train → `data/folds.csv`.
- Text: concat the 5 text cols; lowercase, remove `#URL_…#`/`#EMAIL_…#`/`#PHONE_…#` placeholders and HTML, split camelCase joins.
- TF-IDF: word 1–2 gram, min_df=3, max_features=50000, sublinear_tf=True, English stopwords.
- Tabular: binary flags; one-hot employment_type, required_experience, required_education, function, industry (top 20 + Other), country from location; missing indicators for company_profile, salary_range, requirements, benefits, department; scaled text length.
- Model: LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).
- Tuning: validation set only, same budget per variant (≤ 10 grid combos). Test set used once at the end.
- Metrics: fraud-class F1 (primary), precision, recall, PR-AUC, MCC; threshold 0.5 for main comparison, val-tuned threshold reported separately; seeds 42, 7, 2024 (mean ± std). Choose "best" on validation F1 (tie → PR-AUC). McNemar for top models.
- Anything that learns from data (TF-IDF, scaler, SMOTE, topic model) is fit on train only.

## Output contract (required for every variant)
```
preds/{scenario}_{variant}_oof.npy   # fraud prob on train, 5-fold OOF, train.csv order
preds/{scenario}_{variant}_val.npy
preds/{scenario}_{variant}_test.npy
results/{scenario}_{variant}.csv     # f1, precision, recall, pr_auc, mcc, seed
```
Shared helpers in `common.py`: load_split, build_text, build_tabular, default_vectorizer, default_model, evaluate, save_preds, save_result. Defaults also in `config.yaml`.

## 5 scenarios (one factor changed, everything else at baseline)
| # | Changes | Variants |
|---|---|---|
| S1 Text representation | text vectorizer | TF-IDF word (baseline), + char n-gram, Word2Vec/GloVe mean, Sentence-BERT embedding, no cleaning |
| S2 Multimodal fusion + topics | feature set | text only, tabular only, text+tabular (baseline), + topic features, late fusion. Topic model fit on train → `features/topics.csv` |
| S3 Imbalance | imbalance handling | none, class weight (baseline), undersampling, SMOTE, Borderline-SMOTE/ADASYN; resample inside train/folds only |
| S4 Model comparison | model | NB, LR (baseline), calibrated Linear SVM, BiLSTM, DistilBERT fine-tune |
| S5 Ensemble (mandatory) | combination | Random Forest, XGBoost, soft voting, stacking (OOF, LR meta), cascade SVM → DistilBERT |

Baseline `s0` = TF-IDF (cleaned text) + tabular → LR balanced, threshold 0.5. Every scenario changes exactly one of these and keeps the rest at baseline, so S1–S4 run in parallel without waiting on each other. Week 3: pick the best variant per scenario on val, combine, and check the combination on val against the baseline and each single best (effects may not add up; drop a component that hurts). Factors that don't apply to a model use a fixed rule, not a new search: NB uses equivalent `sample_weight`; DistilBERT/BiLSTM use their own text input (S1 n/a) and weighted loss for imbalance.

Scenario vs optimization: scenarios compare different methods with a hypothesis each; hyperparameter tuning is a separate, equal step for all variants.

## Workflow so no one waits
1. Day 1–2: one person builds split, folds, common.py, config.yaml, runs baseline.
2. Week 1: S5 Stage 1 builds a parametric ensemble framework using fixed candidates (LR, SVM, NB, RF on default features). S1–S4 run in parallel.
3. Week 2: S1–S4 finish and save preds/results. S5 works on Streamlit + SHAP. Mid deadline: all S1–S4 variants in `preds/`.
4. Week 3: final model = best choice from each of S1–S4 (picked on validation); S5 Stage 3 reruns ensemble with best predictions; evaluate once on test; compare with Stage 1.
5. Week 4: analysis, report, Streamlit, repo.

## Environment
- Package manager: **uv** only (no pip/conda). Python 3.11, `.venv` at repo root.
- Add packages with `uv add`, run with `uv run`. Commit `pyproject.toml` and `uv.lock`.
- Heavy deep-learning deps (torch, transformers, bertopic) live in an optional dependency group `dl`, so members who only do classic ML don't need them.

## Repo layout
```
config.yaml  common.py
data/  features/  preds/  results/
notebooks/ 00_split_dan_baseline, 01_eda_topic_modeling, s1_…s5_…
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
- Idea presentation deck (6 slides: Cover, Pendahuluan, Dataset, Metodologi, Skenario, Evaluasi) done; team = Kelompok 5. Member names / PIC still placeholders.
- EDA box in flowchart: either remove or present as planned work (EDA not yet done by team).
- Slide note for S5 should read: built first on baseline, rerun with best config from S1–S4.
- Done: `config.yaml`, `common.py`, `notebooks/00_split_dan_baseline.ipynb`. After dedup 15,787 rows (673 fake): train 11,050 / val 2,368 / test 2,369. Baseline = `s0_baseline` (val F1 0.628 @0.5, 0.740 @tuned 0.805; PR-AUC 0.800; MCC 0.633).
- Usage: `X = prepare(load_split(...))`, then `run_variant(scenario, variant, make_estimator, X_tr, X_va, X_te)` where `make_estimator(seed)` returns an unfitted sklearn estimator taking the prepared DataFrame.
- Next: EDA + topic modeling (`01_…`), S1–S4 in parallel, S5 Stage 1.