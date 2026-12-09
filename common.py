"""Helper bersama untuk semua skenario (S1-S5).

Semua nilai default dibaca dari config.yaml. Apa pun yang belajar dari data
(TF-IDF, scaler, encoder, model topik) dibungkus sebagai transformer sklearn supaya hanya
di-fit pada data train / fold train.

Baseline v2: TF-IDF + tabular + distribusi topik LDA -> LogisticRegression balanced.

Pemakaian minimal:

    from common import *
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    X_tr, X_va, X_te = prepare(train), prepare(val), prepare(test)
    run_variant("s0", "baseline", default_pipeline, X_tr, X_va, X_te)
"""
from __future__ import annotations

import html
import re
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml
from joblib import Memory
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_config()
COLS = CFG["columns"]
ID, LABEL = COLS["id"], COLS["label"]
TEXT_COLS = COLS["text"]
BASELINE = CFG["baseline_version"]


def path(key: str) -> Path:
    """Path absolut dari config, misal path('train')."""
    return ROOT / CFG["paths"][key]


# --------------------------------------------------------------------------- data

def load_raw() -> pd.DataFrame:
    return pd.read_csv(path("raw"))


def load_split(name: str) -> pd.DataFrame:
    """name: 'train' | 'val' | 'test'. Urutan baris = urutan file (acuan semua .npy)."""
    return pd.read_csv(path(name))


def load_folds(train: pd.DataFrame | None = None) -> np.ndarray:
    """Nomor fold (0..k-1) per baris train, sejajar dengan urutan train.csv."""
    train = load_split("train") if train is None else train
    folds = pd.read_csv(path("folds")).set_index(ID)["fold"]
    return folds.loc[train[ID]].to_numpy()


# --------------------------------------------------------------------------- teks

_PLACEHOLDER = re.compile(r"#(?:URL|EMAIL|PHONE)_[^#\s]*#")
_HTML_TAG = re.compile(r"<[^>]+>")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")          # "teamWe" -> "team We"
_PUNCT_JOIN = re.compile(r"(?<=[.!?:;,)])(?=[A-Za-z])")  # "Awesome!Do" -> "Awesome! Do"
_SPACES = re.compile(r"\s+")


def clean_text(s: str) -> str:
    s = html.unescape(s)
    s = _PLACEHOLDER.sub(" ", s)
    s = _HTML_TAG.sub(" ", s)
    s = s.replace("�", " ")
    s = _CAMEL.sub(" ", s)          # harus sebelum lowercase
    s = _PUNCT_JOIN.sub(" ", s)
    return _SPACES.sub(" ", s.lower()).strip()


def build_text(df: pd.DataFrame, clean: bool = True) -> pd.Series:
    """Gabungan 5 kolom teks; clean=False untuk varian S1 'tanpa cleaning'."""
    raw = df[TEXT_COLS].fillna("").astype(str).agg(" ".join, axis=1)
    return raw.map(clean_text) if clean else raw


def prepare(df: pd.DataFrame, clean: bool = True) -> pd.DataFrame:
    """Salinan df + kolom 'text' (input default_pipeline)."""
    return df.assign(text=build_text(df, clean=clean))


# --------------------------------------------------------------------------- tabular

class TabularFeatures(BaseEstimator, TransformerMixin):
    """Fitur tabular default. Input: DataFrame mentah (kolom asli dataset).

    - flag biner apa adanya
    - one-hot kategori; kolom dengan batas top-k -> k teratas + 'infrequent' (Other)
    - indikator kosong untuk company_profile, salary_range, requirements, benefits, department
    - panjang teks: log1p(jumlah kata 5 kolom teks), di-standardisasi
    """

    def __init__(self, columns: dict | None = None):
        self.columns = columns

    def _frame(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = self.columns or COLS
        X = X.copy()
        X["country"] = X["location"].str.split(",").str[0].str.strip()
        cat = list(cols["categorical"])
        X[cat] = X[cat].replace("", np.nan).fillna("Missing").astype(str)
        return X

    def fit(self, X: pd.DataFrame, y=None):
        cols = self.columns or COLS
        X = self._frame(X)
        self.encoders_ = {}
        for c, k in cols["categorical"].items():
            if k is None:
                enc = OneHotEncoder(handle_unknown="ignore")
            else:
                enc = OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=k + 1)
            self.encoders_[c] = enc.fit(X[[c]])
        self.scaler_ = StandardScaler().fit(self._length(X))
        return self

    @staticmethod
    def _length(X: pd.DataFrame) -> np.ndarray:
        words = X[TEXT_COLS].fillna("").astype(str).agg(" ".join, axis=1).str.split().str.len()
        return np.log1p(words.to_numpy(dtype=float)).reshape(-1, 1)

    def transform(self, X: pd.DataFrame):
        cols = self.columns or COLS
        X = self._frame(X)
        binary = X[cols["binary"]].to_numpy(dtype=float)
        missing = X[cols["missing_indicator"]].isna().to_numpy(dtype=float)
        onehot = [self.encoders_[c].transform(X[[c]]) for c in cols["categorical"]]
        length = self.scaler_.transform(self._length(X))
        return sparse.hstack([binary, missing, *onehot, length], format="csr")

    def get_feature_names_out(self, input_features=None):
        cols = self.columns or COLS
        names = list(cols["binary"]) + [f"missing_{c}" for c in cols["missing_indicator"]]
        for c in cols["categorical"]:
            names += list(self.encoders_[c].get_feature_names_out([c]))
        return np.array(names + ["text_length_log"], dtype=object)


def build_tabular(columns: dict | None = None) -> TabularFeatures:
    """Transformer tabular baru (belum di-fit)."""
    return TabularFeatures(columns)


# --------------------------------------------------------------------------- topik

_VECTORIZER_KEYS = ("min_df", "max_df", "max_features", "token_pattern", "stop_words")


def _fit_topic(texts: np.ndarray, params: dict):
    """Hitung kata -> LDA. Hasil sama untuk teks dan params yang sama (random_state tetap)."""
    vec = CountVectorizer(**{k: params[k] for k in _VECTORIZER_KEYS})
    counts = vec.fit_transform(texts)
    lda = LatentDirichletAllocation(**{k: v for k, v in params.items() if k not in _VECTORIZER_KEYS}, n_jobs=-1)
    return vec, lda.fit(counts)


# Fit LDA ~1 menit; fold yang sama dipakai banyak varian dan seed, jadi hasilnya disimpan di disk.
_fit_topic_cached = Memory(ROOT / CFG["paths"]["cache"], verbose=0).cache(_fit_topic)


class TopicFeatures(BaseEstimator, TransformerMixin):
    """Distribusi topik LDA per lowongan (kolom 'text' dari prepare), konfigurasi dari bagian topic config.yaml.

    Model topik di-fit tanpa label, di dalam pipeline, jadi ikut di-fit ulang di setiap fold.
    cache=True: hasil fit disimpan di .cache/topic per (isi teks, params) dan dipakai ulang bila sama persis.
    """

    def __init__(self, params: dict | None = None, cache: bool = True):
        self.params = params
        self.cache = cache

    @staticmethod
    def _texts(X) -> np.ndarray:
        return np.asarray(X, dtype=object).ravel()

    def fit(self, X, y=None):
        params = {**CFG["topic"], **(self.params or {})}
        fit = _fit_topic_cached if self.cache else _fit_topic
        self.vectorizer_, self.lda_ = fit(self._texts(X), params)
        return self

    def transform(self, X) -> np.ndarray:
        return self.lda_.transform(self.vectorizer_.transform(self._texts(X)))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"topic_{j}" for j in range(self.lda_.n_components)], dtype=object)


def build_topic(**params) -> TopicFeatures:
    """Transformer topik baru (belum di-fit); params menimpa bagian topic config.yaml."""
    return TopicFeatures(params or None)


# --------------------------------------------------------------------------- model

def default_vectorizer(**overrides) -> TfidfVectorizer:
    p = {**CFG["tfidf"], **overrides}
    p["ngram_range"] = tuple(p["ngram_range"])
    return TfidfVectorizer(**p)


def default_model(seed: int = 42, **overrides) -> LogisticRegression:
    return LogisticRegression(**{**CFG["model"], **overrides}, random_state=seed)


def build_features(vectorizer=None, text: bool = True, tabular: bool = True, topic: bool = True) -> ColumnTransformer:
    """Teks (TF-IDF dari kolom 'text') + tabular (kolom mentah) + distribusi topik (LDA dari kolom 'text').

    Ketiga bagian bisa dimatikan sendiri-sendiri, misal S2 'teks saja' = build_features(tabular=False, topic=False).
    """
    parts = []
    if text:
        parts.append(("text", vectorizer or default_vectorizer(), "text"))
    if tabular:
        raw_cols = sorted(set(TEXT_COLS) | set(COLS["binary"]) | set(COLS["missing_indicator"])
                          | (set(COLS["categorical"]) - {"country"}) | {"location"})
        parts.append(("tab", build_tabular(), raw_cols))
    if topic:
        parts.append(("topic", build_topic(), "text"))
    return ColumnTransformer(parts, sparse_threshold=1.0)


def default_pipeline(seed: int = 42) -> Pipeline:
    """Baseline v2: TF-IDF + tabular + distribusi topik -> LogisticRegression."""
    return Pipeline([("features", build_features()), ("model", default_model(seed))])


# --------------------------------------------------------------------------- evaluasi

def evaluate(y_true, prob, threshold: float | None = None) -> dict:
    """Metrik kelas fraud (positif = 1)."""
    threshold = CFG["eval"]["threshold"] if threshold is None else threshold
    y_true = np.asarray(y_true)
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, prob),
        "mcc": matthews_corrcoef(y_true, pred),
        "threshold": threshold,
    }


def best_threshold(y_true, prob) -> float:
    """Threshold yang memaksimalkan F1 (dipakai pada validasi)."""
    p, r, t = precision_recall_curve(y_true, prob)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def oof_predict(make_estimator: Callable, X: pd.DataFrame, y, folds: np.ndarray, seed: int = 42) -> np.ndarray:
    """Probabilitas fraud out-of-fold pada train; estimator dibuat ulang per fold."""
    y = np.asarray(y)
    oof = np.zeros(len(X))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        est = make_estimator(seed).fit(X[tr], y[tr])
        oof[te] = est.predict_proba(X[te])[:, 1]
    return oof


# --------------------------------------------------------------------------- output contract

def save_preds(scenario: str, variant: str, oof, val, test) -> None:
    out = path("preds")
    out.mkdir(exist_ok=True)
    for split, arr in (("oof", oof), ("val", val), ("test", test)):
        np.save(out / f"{scenario}_{variant}_{split}.npy", np.asarray(arr, dtype=float))


def save_result(scenario: str, variant: str, rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """rows: satu dict per (seed, threshold_type) berisi metrik dari evaluate()."""
    df = pd.DataFrame(rows)
    df.insert(0, "baseline", BASELINE)
    df.insert(0, "variant", variant)
    df.insert(0, "scenario", scenario)
    out = path("results")
    out.mkdir(exist_ok=True)
    df.to_csv(out / f"{scenario}_{variant}.csv", index=False)
    return df


def read_result(file: str | Path) -> pd.DataFrame:
    """Baca satu results/*.csv. File tanpa kolom 'baseline' dibuat sebelum v2, jadi ditandai 'v1'."""
    df = pd.read_csv(file)
    if "baseline" not in df:
        df.insert(2, "baseline", "v1")
    return df


def check_baseline(names=None) -> pd.DataFrame:
    """Versi baseline tiap file di results/ (atau hanya `names`, misal ['s0_baseline', 's3_smote']).

    Kolom 'perlu_ulang' = True bila file dibuat dengan baseline lama: jalankan ulang variannya setelah merge master.
    Prediksi di preds/ ikut versi file results/ dengan nama yang sama.
    """
    files = sorted(path("results").glob("*.csv")) if names is None else [path("results") / f"{n}.csv" for n in names]
    rows = [{"name": f.stem, "baseline": read_result(f)["baseline"].iloc[0] if f.exists() else "tidak ada"}
            for f in files]
    out = pd.DataFrame(rows, columns=["name", "baseline"]).set_index("name")
    out["perlu_ulang"] = out["baseline"] != BASELINE
    return out


def summarize(results: pd.DataFrame, metrics=("f1", "precision", "recall", "pr_auc", "mcc")) -> pd.DataFrame:
    """mean ± std antar seed, per (split, threshold_type)."""
    g = results.groupby(["split", "threshold_type"])[list(metrics)].agg(["mean", "std"]).fillna(0)
    return g.apply(lambda r: pd.Series({m: f"{r[(m, 'mean')]:.4f} ± {r[(m, 'std')]:.4f}" for m in metrics}), axis=1)


def compare_results(scenario: str, baseline: str = "s0_baseline", split: str = "val",
                    threshold_type: str = "default") -> pd.DataFrame:
    """Rata-rata metrik antar seed untuk semua varian satu skenario + baseline.

    Diurutkan menurut F1 (tie -> PR-AUC); kolom delta_f1 = selisih terhadap baseline.
    Kolom 'baseline' = versi baseline saat hasil dibuat; ada peringatan bila tidak sama dengan versi sekarang.
    """
    files = [path("results") / f"{baseline}.csv", *sorted(path("results").glob(f"{scenario}_*.csv"))]
    df = pd.concat([read_result(f) for f in dict.fromkeys(files) if f.exists()], ignore_index=True)
    df = df[(df["split"] == split) & (df["threshold_type"] == threshold_type)]
    df["name"] = df["scenario"] + "_" + df["variant"]
    metrics = ["f1", "precision", "recall", "pr_auc", "mcc"]
    out = df.groupby("name")[metrics].mean()
    out["f1_std"] = df.groupby("name")["f1"].std().fillna(0)
    out["n_seeds"] = df.groupby("name")["seed"].nunique()
    out["delta_f1"] = out["f1"] - out.loc[baseline, "f1"]
    out["baseline"] = df.groupby("name")["baseline"].first()
    lama = out.index[out["baseline"] != BASELINE].tolist()
    if lama:
        warnings.warn(f"Dibuat dengan baseline lama (bukan {BASELINE}), jalankan ulang setelah merge master: {lama}",
                      stacklevel=2)
    return out.sort_values(["f1", "pr_auc"], ascending=False).round(4)


def run_variant(scenario: str, variant: str, make_estimator: Callable,
                X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame,
                seeds=None, folds: np.ndarray | None = None) -> pd.DataFrame:
    """Jalur standar satu varian: OOF 5-fold, fit train penuh, prediksi val & test.

    Metrik hanya dihitung di validasi (test disimpan sebagai prediksi, dievaluasi sekali di akhir).
    File .npy disimpan dari seed pertama; metrik dilaporkan untuk semua seed.
    """
    seeds = CFG["eval"]["seeds"] if seeds is None else seeds
    folds = load_folds(X_train) if folds is None else folds
    y_tr, y_va = X_train[LABEL].to_numpy(), X_val[LABEL].to_numpy()
    rows = []
    for i, seed in enumerate(seeds):
        oof = oof_predict(make_estimator, X_train, y_tr, folds, seed)
        est = make_estimator(seed).fit(X_train, y_tr)
        p_val, p_test = est.predict_proba(X_val)[:, 1], est.predict_proba(X_test)[:, 1]
        if i == 0:
            save_preds(scenario, variant, oof, p_val, p_test)
        rows.append({"seed": seed, "split": "val", "threshold_type": "default", **evaluate(y_va, p_val)})
        rows.append({"seed": seed, "split": "val", "threshold_type": "val_tuned",
                     **evaluate(y_va, p_val, best_threshold(y_va, p_val))})
        rows.append({"seed": seed, "split": "oof", "threshold_type": "default", **evaluate(y_tr, oof)})
    return save_result(scenario, variant, rows)
