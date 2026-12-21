"""Logika aplikasi Streamlit (tanpa UI): katalog skenario, hasil, prediksi validasi/test, model demo.

Semua angka berasal dari output contract repo (results/*.csv dan preds/*_{val,test}.npy), jadi varian
baru yang mengikuti contract otomatis ikut tampil.

Model untuk halaman "Cek lowongan" dilatih sekali di data train lalu disimpan di models/ (tidak di-commit):

    uv run python app/core.py          # latih model demo yang belum ada (opsional; --force = latih ulang)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")   # server gratis: CPU dan memori terbatas

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, Path(__file__).resolve().parent):   # common.py di root, demo_models.py di app/
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import BASELINE, COLS, LABEL, TEXT_COLS, evaluate, load_split, path, prepare, read_result  # noqa: E402

import demo_models as dm  # noqa: E402

MODEL_DIR = ROOT / "models"
THRESHOLD = 0.5

# --------------------------------------------------------------------------- katalog skenario

BASELINE_NAME = "s0_baseline"

SCENARIOS = {
    "s1": {
        "judul": "S1 · Representasi teks", "pic": "Jasmine Putri Alesyah", "faktor": "Vectorizer teks",
        "hipotesis": "Representasi lain menangkap pola penulisan penipu lebih baik daripada TF-IDF word 1–2 gram.",
        "baseline": "TF-IDF word 1–2 gram (baseline)",
        "varian": {"bow": "Bag of Words (hitungan)", "word_char": "Word + char n-gram",
                   "noclean": "Tanpa cleaning teks", "word13": "TF-IDF word 1–3 gram",
                   "char": "TF-IDF char 3–5 gram", "svd": "TF-IDF + SVD 300 komponen"},
    },
    "s2": {
        "judul": "S2 · Fusion fitur", "pic": "Ahmad Fadhilah Mappisara", "faktor": "Susunan fitur (modalitas)",
        "hipotesis": "Gabungan teks, tabular, dan topik lebih baik daripada satu modalitas.",
        "baseline": "Teks + tabular + topik (baseline)",
        "varian": {"text": "Teks saja", "notopic": "Teks + tabular, tanpa topik",
                   "late": "Late fusion (rata-rata 3 model)", "tab": "Tabular saja"},
    },
    "s3": {
        "judul": "S3 · Penanganan imbalance", "pic": "Ignatius Devon Andri Putra", "faktor": "Cara menangani kelas 4,8%",
        "hipotesis": "Oversampling sintetis menaikkan recall tanpa banyak false positive.",
        "baseline": "class_weight balanced (baseline)",
        "varian": {"synonym": "Oversampling sinonim (WordNet)", "smote": "SMOTE", "adasyn": "ADASYN", "bsmote": "Borderline-SMOTE",
                   "none": "Tanpa penanganan", "under": "Random undersampling"},
    },
    "s4": {
        "judul": "S4 · Perbandingan model", "pic": "Muhammad Aditya Handrian", "faktor": "Algoritma",
        "hipotesis": "Model yang lebih kuat (SVM, deep learning) menaikkan F1 dibanding Logistic Regression.",
        "baseline": "Logistic Regression (baseline)",
        "varian": {"svm": "Linear SVM terkalibrasi", "distilbert": "DistilBERT (fine-tune)",
                   "bilstm": "BiLSTM", "nb": "Naive Bayes"},
    },
    "s5": {
        "judul": "S5 · Ensemble learning (wajib)", "pic": "Muhammad Davin Aulia Risky", "faktor": "Cara menggabungkan model",
        "hipotesis": "Gabungan model yang beragam mengalahkan model tunggal terbaik.",
        "baseline": "Logistic Regression (baseline)",
        "varian": {"final_vote": "Soft voting (tahap final)", "final_stack": "Stacking (tahap final)",
                   "final_cascade": "Cascade SVM → DistilBERT (tahap final)",
                   "stack": "Stacking Stage 1 (meta-model LR di atas OOF)", "cascade": "Cascade SVM → XGBoost (Stage 1)",
                   "vote": "Soft voting (Stage 1)", "xgb": "XGBoost (boosting)", "rf": "Random Forest (bagging)",
                   "base_svm": "Kandidat: SVM terkalibrasi", "base_nb": "Kandidat: Naive Bayes"},
    },
}

# Kandidat S5 hanya bahan ensemble, bukan varian yang dilaporkan.
NOT_REPORTED = {"s5_base_svm", "s5_base_nb"}


def label(name: str) -> str:
    """Nama tampilan untuk file hasil, misal 's4_svm' -> 'Linear SVM terkalibrasi'."""
    if name == BASELINE_NAME:
        return "Baseline v2 (LR)"
    sc, _, var = name.partition("_")
    return SCENARIOS.get(sc, {}).get("varian", {}).get(var, name)


def scenario_of(name: str) -> str:
    return name.partition("_")[0]


# --------------------------------------------------------------------------- hasil (results/*.csv)

METRICS = ["f1", "precision", "recall", "pr_auc", "mcc"]
METRIC_LABEL = {"f1": "F1 palsu", "precision": "Precision", "recall": "Recall", "pr_auc": "PR-AUC", "mcc": "MCC"}


def load_results() -> pd.DataFrame:
    files = sorted(path("results").glob("*.csv"))
    df = pd.concat([read_result(f) for f in files], ignore_index=True)
    df["name"] = df["scenario"] + "_" + df["variant"]
    return df[df["split"] == "val"]


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per varian: rata-rata metrik validasi antar seed @0,5 + F1 pada ambang hasil tuning."""
    d = results[results["threshold_type"] == "default"]
    t = results[results["threshold_type"] == "val_tuned"]
    out = d.groupby("name")[METRICS].mean()
    out["f1_std"] = d.groupby("name")["f1"].std().fillna(0)
    out["n_seed"] = d.groupby("name")["seed"].nunique()
    out["f1_tuned"] = t.groupby("name")["f1"].mean()
    out["thr_tuned"] = t.groupby("name")["threshold"].mean()
    out["baseline_versi"] = d.groupby("name")["baseline"].first()
    out["delta_f1"] = out["f1"] - out.loc[BASELINE_NAME, "f1"]
    out["skenario"] = [scenario_of(n) for n in out.index]
    out["varian"] = [label(n) for n in out.index]
    return out.sort_values(["skenario", "f1", "pr_auc"], ascending=[True, False, False])


def scenario_table(summ: pd.DataFrame, sc: str) -> pd.DataFrame:
    """Varian satu skenario + baseline, urut F1 (seri -> PR-AUC)."""
    rows = summ[(summ["skenario"] == sc) | (summ.index == BASELINE_NAME)].copy()
    rows.loc[BASELINE_NAME, "varian"] = SCENARIOS[sc]["baseline"]
    return rows.sort_values(["f1", "pr_auc"], ascending=False)


def best_per_scenario(summ: pd.DataFrame) -> pd.DataFrame:
    rep = summ[~summ.index.isin(NOT_REPORTED) & (summ["skenario"] != "s0")]
    best = rep.sort_values(["f1", "pr_auc"], ascending=False).groupby("skenario").head(1)
    return best.sort_values("skenario")


# --------------------------------------------------------------------------- prediksi validasi (preds/*_val.npy)

def y_val() -> np.ndarray:
    return load_split("val")[LABEL].to_numpy()


def val_pred(name: str) -> np.ndarray | None:
    f = path("preds") / f"{name}_val.npy"
    return np.load(f) if f.exists() else None


def y_test() -> np.ndarray:
    return load_split("test")[LABEL].to_numpy()


def test_pred(name: str) -> np.ndarray | None:
    f = path("preds") / f"{name}_test.npy"
    return np.load(f) if f.exists() else None


def load_report_table(filename: str) -> pd.DataFrame | None:
    f = ROOT / "laporan" / "tabel" / filename
    return pd.read_csv(f) if f.exists() else None


def test_summary(val_summ: pd.DataFrame) -> pd.DataFrame:
    """Evaluasi test set (seed 42) untuk semua varian yang dilaporkan dan punya preds/*_test.npy."""
    y = y_test()
    rows = []
    for name, r in val_summ.iterrows():
        if name in NOT_REPORTED:
            continue
        p = test_pred(name)
        if p is None:
            continue
        m_def = evaluate(y, p, THRESHOLD)
        thr_t = float(r["thr_tuned"]) if pd.notna(r["thr_tuned"]) else THRESHOLD
        m_tun = evaluate(y, p, thr_t)
        cm = confusion(y, p, THRESHOLD)
        rows.append({
            "name": name, "skenario": r["skenario"], "varian": r["varian"],
            "f1": m_def["f1"], "precision": m_def["precision"], "recall": m_def["recall"],
            "pr_auc": m_def["pr_auc"], "mcc": m_def["mcc"],
            "f1_val": float(r["f1"]), "f1_tuned": m_tun["f1"], "thr_tuned": thr_t,
            "tp": cm["tp"], "fp": cm["fp"],
        })
    out = pd.DataFrame(rows).set_index("name")
    out["delta_f1"] = out["f1"] - out.loc[BASELINE_NAME, "f1"]
    return out.sort_values(["f1", "pr_auc"], ascending=False)


def confusion(y: np.ndarray, prob: np.ndarray, thr: float = THRESHOLD) -> dict:
    pred = prob >= thr
    return {"tp": int((pred & (y == 1)).sum()), "fn": int((~pred & (y == 1)).sum()),
            "fp": int((pred & (y == 0)).sum()), "tn": int((~pred & (y == 0)).sum())}


def mcnemar(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, thr: float = THRESHOLD) -> dict:
    """Uji McNemar eksak (binomial) seperti notebook S5: hanya kasus yang diprediksi berbeda yang dihitung."""
    ok_a, ok_b = (pa >= thr) == y, (pb >= thr) == y
    only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"both": int((ok_a & ok_b).sum()), "only_a": only_a, "only_b": only_b,
            "neither": int((~ok_a & ~ok_b).sum()), "p": float(p)}


# --------------------------------------------------------------------------- model demo

# Varian terbaik tiap skenario (F1 validation) + baseline; resep disalin dari notebook pemiliknya.
DEMO_MODELS = {
    "s5_stack": ("S5 · Stacking Stage 1 (ensemble ringan)", dm.make_s5_stack),
    "s4_svm": ("S4 · Linear SVM terkalibrasi", dm.make_s4_svm),
    "s2_text": ("S2 · Teks saja", dm.make_s2_text),
    "s1_bow": ("S1 · Bag of Words", dm.make_s1_bow),
    "s3_synonym": ("S3 · Oversampling sinonim (WordNet)", dm.make_s3_synonym),
    "s0_baseline": ("Baseline v2 · Logistic Regression", dm.make_s0_baseline),
}


def model_file(key: str) -> Path:
    return MODEL_DIR / f"app_{key}.pkl"   # *.pkl ada di .gitignore


def train_model(key: str):
    train = prepare(load_split("train"))
    model = DEMO_MODELS[key][1](42).fit(train, train[LABEL].to_numpy())
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, model_file(key))
    return model


def load_model(key: str):
    f = model_file(key)
    return single_thread(joblib.load(f) if f.exists() else train_model(key))


def single_thread(model):
    """Prediksi memakai satu thread; hasil sama, memori lebih hemat."""
    for m in (model.members_.values() if is_stack(model) else [model]):
        topic = m.named_steps["features"].named_transformers_.get("topic")
        if topic is not None:
            topic.lda_.n_jobs = 1
        if "n_jobs" in m.named_steps["model"].get_params():
            m.named_steps["model"].set_params(n_jobs=1)
    return model


METRICS_FILE = MODEL_DIR / "app_metrics.json"


def load_app_metrics() -> dict:
    return json.loads(METRICS_FILE.read_text(encoding="utf-8"))


def to_frame(form: dict) -> pd.DataFrame:
    """Input form -> DataFrame satu baris dengan kolom mentah dataset; isian kosong = NaN (missing)."""
    cols = (TEXT_COLS + list(COLS["binary"]) + list(COLS["missing_indicator"])
            + [c for c in COLS["categorical"] if c != "country"] + ["location"])
    row = {}
    for c in dict.fromkeys(cols):
        v = form.get(c, "")
        if c in COLS["binary"]:
            row[c] = int(bool(v))
        else:
            v = str(v).strip() if v is not None else ""
            row[c] = v if v else np.nan
    df = pd.DataFrame([row])
    for c in df.columns:
        if c not in COLS["binary"]:
            df[c] = df[c].astype(object)
    df["location"] = df["location"].astype("string")   # lokasi kosong: .str di common.py butuh dtype string
    return prepare(df)


def _coef(clf) -> np.ndarray:
    if hasattr(clf, "coef_"):
        return np.ravel(clf.coef_)
    # CalibratedClassifierCV(LinearSVC): rata-rata koefisien SVM dari tiap fold kalibrasi
    return np.mean([np.ravel(c.estimator.coef_) for c in clf.calibrated_classifiers_], axis=0)


TAB_NAMES = {"telecommuting": "kerja jarak jauh", "has_company_logo": "punya logo perusahaan",
             "has_questions": "ada pertanyaan screening", "text_length_log": "panjang teks"}


def topic_words(model, j: int, n: int = 6) -> list[str]:
    topic = model.named_steps["features"].named_transformers_["topic"]
    vocab = topic.vectorizer_.get_feature_names_out()
    return list(vocab[np.argsort(topic.lda_.components_[j])[::-1][:n]])


def pretty(model, name: str) -> str:
    part, _, feat = name.partition("__")
    if part == "text":
        return f"kata “{feat}”"
    if part == "topic":
        j = int(feat.split("_")[-1])
        return f"topik {j} ({', '.join(topic_words(model, j, 3))})"
    if feat in TAB_NAMES:
        return TAB_NAMES[feat]
    if feat.startswith("missing_"):
        return f"{feat[8:]} kosong"
    for c in COLS["categorical"]:
        if feat.startswith(c + "_"):
            v = feat[len(c) + 1:]
            return f"{c} = {'lainnya' if v.startswith('infrequent') else v}"
    return feat


def is_stack(model) -> bool:
    return isinstance(model, dm.StackingDemo) or (hasattr(model, "members_") and hasattr(model, "meta_"))


def linear_part(model):
    """Pipeline linear untuk penjelasan fitur; untuk stacking dipakai anggota SVM (bobot meta terbesar)."""
    return model.members_["s5_base_svm"] if is_stack(model) else model


def topic_part(model):
    """Pipeline yang punya fitur topik LDA, atau None (misal S2 'teks saja')."""
    m = model.members_["s0_baseline"] if is_stack(model) else model
    return m if "topic" in m.named_steps["features"].named_transformers_ else None


def explain(model, row: pd.DataFrame, k: int = 8) -> pd.DataFrame:
    """Kontribusi fitur = nilai fitur × koefisien model linear (positif mendorong ke 'palsu')."""
    model = linear_part(model)
    feats = model.named_steps["features"]
    X = sparse.csr_matrix(feats.transform(row))
    contrib = X.multiply(_coef(model.named_steps["model"])).toarray().ravel()
    names = feats.get_feature_names_out()
    idx = np.flatnonzero(contrib)
    top = idx[np.argsort(-np.abs(contrib[idx]))][:k]
    return pd.DataFrame({"fitur": [pretty(model, names[i]) for i in top], "kontribusi": contrib[top]})


def explain_members(model, row: pd.DataFrame) -> pd.DataFrame:
    """Stacking: probabilitas tiap anggota dan kontribusinya ke meta-model (bobot × logit probabilitas)."""
    probs = model.member_probs(row).ravel()
    w = model.meta_.coef_.ravel()
    return pd.DataFrame({"fitur": [label(n) for n in model.MEMBERS], "probabilitas": probs,
                         "bobot": w, "kontribusi": w * model._z(probs)})


def topics(model, row: pd.DataFrame, k: int = 3) -> pd.DataFrame | None:
    model = topic_part(model)
    if model is None:
        return None
    topic = model.named_steps["features"].named_transformers_["topic"]
    dist = topic.transform(row["text"]).ravel()
    top = np.argsort(dist)[::-1][:k]
    return pd.DataFrame({"topik": top, "porsi": dist[top],
                         "kata teratas": [", ".join(topic_words(model, j)) for j in top]})


if __name__ == "__main__":
    import time
    force = "--force" in sys.argv   # latih ulang walau file model sudah ada
    for key, (desc, _) in DEMO_MODELS.items():
        if model_file(key).exists() and not force:
            print(f"lewati {key}: sudah ada {model_file(key).name}")
            continue
        t = time.time()
        print(f"melatih {key}: {desc} ...", flush=True)
        train_model(key)
        print(f"  selesai {time.time() - t:.0f} dtk -> {model_file(key)}", flush=True)
    print("baseline versi:", BASELINE)
