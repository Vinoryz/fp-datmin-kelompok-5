"""Resep model demo untuk halaman "Cek lowongan": varian terbaik tiap skenario (S1–S5).

Setiap resep disalin dari notebook pemilik skenarionya (tanpa mengubah notebook):
- s1_bow     : notebooks/s1_representasi_teks.ipynb  make_bow
- s2_text    : notebooks/s2_fitur.ipynb        make_s2_text
- s3_synonym : notebooks/s3_imbalance.ipynb    make_synonym (korpus wordnet diunduh otomatis saat melatih)
- s4_svm     : notebooks/s4_model.ipynb        make_svm
- s5_stack   : notebooks/s5_ensemble.ipynb     make_svm/make_nb/make_rf/make_xgb + stacking (meta LR di atas OOF)
- s0_baseline: common.default_pipeline

Semua model di-fit pada data train penuh (seed 42), sama seperti file preds/*_val.npy.
Kelas di file ini harus tetap di modul ini supaya file models/app_*.pkl bisa dibaca ulang.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.special import logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from common import TEXT_COLS, build_features, default_model, default_pipeline, path, prepare


# --------------------------------------------------------------------------- S1–S4

def make_s1_bow(seed: int = 42):
    vec = CountVectorizer(ngram_range=(1, 2), min_df=5, max_features=50000)
    return Pipeline([("features", build_features(vectorizer=vec)), ("model", default_model(seed))])


def make_s2_text(seed: int = 42):
    return Pipeline([("features", build_features(text=True, tabular=False, topic=False)),
                     ("model", default_model(seed))])


class SynonymOversampler(BaseEstimator):
    """Oversampling lowongan palsu sampai seimbang dengan penggantian sinonim WordNet (resep notebook S3).

    Sinonim diganti di kolom teks mentah, lalu prepare() membangun ulang kolom 'text' (input TF-IDF dan LDA).
    """

    def __init__(self, p_replace: float = 0.15, random_state: int = 42):
        self.p_replace = p_replace
        self.random_state = random_state

    @staticmethod
    def _synonyms(word: str) -> list[str]:
        from nltk.corpus import wordnet as wn
        names = (lm.name().replace("_", " ").lower() for syn in wn.synsets(word) for lm in syn.lemmas())
        return sorted({w for w in names if w != word and w.isalpha()})

    def _replace(self, text, rng):
        if not isinstance(text, str) or not text.strip():
            return text
        out = []
        for w in text.split():
            if w.isalpha() and len(w) > 3 and rng.random() < self.p_replace:
                syns = self._synonyms(w.lower())
                w = rng.choice(syns) if syns else w
            out.append(w)
        return " ".join(out)

    def fit_resample(self, X, y):
        import random

        import nltk
        import pandas as pd
        nltk.download("wordnet", quiet=True)   # sekali unduh; sama seperti notebook S3
        nltk.download("omw-1.4", quiet=True)
        rng, y = random.Random(self.random_state), np.asarray(y)
        pos = np.flatnonzero(y == 1)
        n_add = int((y == 0).sum() - len(pos))
        if n_add <= 0:
            return X, y
        aug = X.iloc[[rng.choice(pos) for _ in range(n_add)]].copy()
        for c in TEXT_COLS:
            aug[c] = aug[c].apply(lambda t: self._replace(t, rng))
        return prepare(pd.concat([X, aug], ignore_index=True)), np.concatenate([y, np.ones(n_add, dtype=y.dtype)])


def make_s3_synonym(seed: int = 42):
    from imblearn.pipeline import Pipeline as ImbPipeline
    return ImbPipeline([("sampler", SynonymOversampler(random_state=seed)), ("features", build_features()),
                        ("model", default_model(seed, class_weight=None))])


def make_s4_svm(seed: int = 42):
    svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=20000, random_state=seed)
    return Pipeline([("features", build_features()),
                     ("model", CalibratedClassifierCV(svm, method="sigmoid", cv=5))])


# --------------------------------------------------------------------------- S5 (kandidat Stage 1)

class SortedIndices(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return sparse.csr_matrix(X).sorted_indices()


class NonNegative(BaseEstimator, TransformerMixin):
    """Geser kolom yang punya nilai negatif di train supaya minimum = 0 (nilai lebih kecil di-clip)."""

    def fit(self, X, y=None):
        mins = np.asarray(X.min(axis=0).todense()).ravel()
        self.neg_ = np.where(mins < 0)[0]
        self.keep_ = np.where(mins >= 0)[0]
        self.min_ = mins[self.neg_]
        return self

    def transform(self, X):
        X = sparse.csr_matrix(X)
        shifted = np.clip(X[:, self.neg_].toarray() - self.min_, 0, None)
        return sparse.hstack([X[:, self.keep_], sparse.csr_matrix(shifted)], format="csr")


class BalancedComplementNB(ComplementNB):
    def fit(self, X, y, sample_weight=None):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def _s5_svm(seed):
    return Pipeline([("features", build_features()),
                     ("model", CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=10000,
                                                                random_state=seed)))])


def _s5_nb(seed):
    return Pipeline([("features", build_features()), ("nonneg", NonNegative()), ("model", BalancedComplementNB())])


def _s5_rf(seed):
    return Pipeline([("features", build_features()),
                     ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                      n_jobs=-1, random_state=seed))])


def _s5_xgb(seed, spw):
    from xgboost import XGBClassifier
    return Pipeline([("features", build_features()), ("sort", SortedIndices()),
                     ("model", XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=6, scale_pos_weight=spw,
                                             tree_method="hist", device="cpu", random_state=seed))])


class StackingDemo(BaseEstimator, ClassifierMixin):
    """Stacking S5 Stage 1: kandidat di-fit di train penuh; meta-model LR dilatih di prediksi OOF kandidat
    (preds/{kandidat}_oof.npy), persis seperti notebook S5. class_weight meta-model mengikuti
    kolom meta_class_weight di results/s5_stack.csv."""

    MEMBERS = ["s0_baseline", "s5_base_svm", "s5_base_nb", "s5_rf", "s5_xgb"]

    def __init__(self, seed: int = 42):
        self.seed = seed

    @staticmethod
    def _z(probs: np.ndarray) -> np.ndarray:
        return logit(np.clip(probs, 1e-6, 1 - 1e-6))

    def fit(self, X, y):
        import pandas as pd
        y = np.asarray(y)
        spw = (y == 0).sum() / (y == 1).sum()
        # Meta-model dulu (cepat): dilatih di OOF kandidat yang tersimpan di preds/.
        cw = pd.read_csv(path("results") / "s5_stack.csv", keep_default_na=False)["meta_class_weight"].iloc[0]
        self.meta_class_weight_ = None if str(cw) in ("None", "") else str(cw)
        oof = np.column_stack([np.load(path("preds") / f"{n}_oof.npy") for n in self.MEMBERS])
        self.meta_ = default_model(self.seed, class_weight=self.meta_class_weight_).fit(self._z(oof), y)
        makers = {"s0_baseline": default_pipeline, "s5_base_svm": _s5_svm, "s5_base_nb": _s5_nb,
                  "s5_rf": _s5_rf, "s5_xgb": lambda s: _s5_xgb(s, spw)}
        self.members_ = {n: makers[n](self.seed).fit(X, y) for n in self.MEMBERS}
        self.classes_ = np.array([0, 1])
        return self

    def member_probs(self, X) -> np.ndarray:
        return np.column_stack([self.members_[n].predict_proba(X)[:, 1] for n in self.MEMBERS])

    def predict_proba(self, X):
        return self.meta_.predict_proba(self._z(self.member_probs(X)))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_s5_stack(seed: int = 42):
    return StackingDemo(seed)


def make_s0_baseline(seed: int = 42):
    return default_pipeline(seed)
