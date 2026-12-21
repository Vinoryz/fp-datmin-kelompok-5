"""Aplikasi Streamlit Kelompok 5: deteksi lowongan kerja palsu + hasil semua skenario (S1–S5) & evaluasi akhir.

    uv run streamlit run app/streamlit_app.py

Halaman:
- Ringkasan        : hasil terbaik tiap skenario dan F1 semua varian (validation).
- Cek lowongan     : isi/tempel lowongan -> label, probabilitas, fitur penentu, topik LDA.
- Hasil skenario   : tabel metrik, kurva precision-recall, dan confusion matrix per skenario.
- Evaluasi akhir   : hasil evaluasi test set untuk semua varian, perbandingan val vs test, kurva PR & confusion matrix.
- Uji McNemar      : bandingkan dua varian pada validation atau test set.
- Data & EDA       : ringkasan dataset dan temuan EDA (data train).

Semua angka hasil dibaca dari results/*.csv dan preds/*_{val,test}.npy.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import core
from common import LABEL, load_split

st.set_page_config(page_title="Deteksi Lowongan Palsu · Kelompok 5", page_icon=":material/policy:", layout="wide")

ASLI, PALSU, ABU, TOP, MUDA = "#2F6DB5", "#D9731A", "#8A8F98", "#1F5FA8", "#A9B8CA"
NOTE_VAL = "Validation set (n = 2.368, 101 palsu) dipakai untuk pemilihan model. Hasil evaluasi test set ada di halaman Evaluasi akhir."
NOTE_TEST = "Test set (n = 2.369, 101 palsu), dievaluasi di tahap akhir (seed 42)."


# --------------------------------------------------------------------------- data bersama (di-cache)

def _dir_sig(folder: str, pattern: str) -> tuple[tuple[str, int], ...]:
    """Tanda tangan daftar berkas agar cache otomatis ter-refresh saat file results/ atau preds/ berubah."""
    return tuple((f.name, f.stat().st_size) for f in sorted(core.path(folder).glob(pattern)))


@st.cache_data
def _results(sig: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    return core.load_results()


def results() -> pd.DataFrame:
    return _results(_dir_sig("results", "*.csv"))


@st.cache_data
def _summ(sig: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    return core.summary(_results(sig))


def summ() -> pd.DataFrame:
    return _summ(_dir_sig("results", "*.csv"))


@st.cache_data
def y_val() -> np.ndarray:
    return core.y_val()


@st.cache_data
def _val_pred(name: str, sig: tuple[tuple[str, int], ...]):
    return core.val_pred(name)


def val_pred(name: str):
    return _val_pred(name, _dir_sig("preds", "*_val.npy"))


@st.cache_data
def _test_summ(res_sig: tuple[tuple[str, int], ...], pred_sig: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    return core.test_summary(_summ(res_sig))


def test_summ() -> pd.DataFrame:
    return _test_summ(_dir_sig("results", "*.csv"), _dir_sig("preds", "*_test.npy"))


@st.cache_data
def y_test() -> np.ndarray:
    return core.y_test()


@st.cache_data
def _test_pred(name: str, sig: tuple[tuple[str, int], ...]):
    return core.test_pred(name)


def test_pred(name: str):
    return _test_pred(name, _dir_sig("preds", "*_test.npy"))


@st.cache_resource   # satu salinan di memori untuk semua pengunjung (hanya dibaca)
def split(name: str) -> pd.DataFrame:
    return load_split(name)


@st.cache_data
def app_val_f1(key: str) -> dict:
    """Metrik validation model aplikasi, dihitung sekali dengan app/hitung_metrik.py (hemat memori server)."""
    return core.load_app_metrics()[key]


@st.cache_resource(max_entries=1, show_spinner="Menyiapkan model...")   # satu model di memori
def model(key: str):
    return core.load_model(key)



def pct(x: float) -> str:
    return f"{x:.1%}".replace(".", ",")


def num(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


# --------------------------------------------------------------------------- halaman: ringkasan

def page_ringkasan():
    st.title("Deteksi lowongan kerja palsu")
    st.caption("Kelompok 5 · FP Data Mining · data multimodal (teks + tabular), topic modeling, dan ensemble learning")

    s = summ()
    base = s.loc[core.BASELINE_NAME]
    best = core.best_per_scenario(s)
    top = best.sort_values(["f1", "pr_auc"], ascending=False).iloc[0]

    c = st.columns(4)
    c[0].metric("Lowongan setelah dedup", "15.787", "673 palsu (4,3%)", delta_color="off")
    c[1].metric("Varian diuji", f"{len(s) - 1 - len(core.NOT_REPORTED & set(s.index))}", "5 skenario", delta_color="off")
    c[2].metric("F1 baseline v2", num(base.f1), f"precision {num(base.precision, 2)}, recall {num(base.recall, 2)}",
                delta_color="off")
    c[3].metric(f"F1 terbaik: {top.varian}", num(top.f1), f"{top.delta_f1:+.3f} vs baseline".replace(".", ","))

    st.subheader("Varian terbaik tiap skenario")
    cols = st.columns(len(best))
    for col, (name, r) in zip(cols, best.iterrows()):
        info = core.SCENARIOS[r.skenario]
        with col.container(border=True):
            st.markdown(f"**{info['judul']}**")
            st.caption(f"PIC: {info['pic']}")
            st.metric(r.varian, num(r.f1), f"{r.delta_f1:+.3f}".replace(".", ","))

    st.subheader("F1 kelas palsu semua varian")
    d = s[~s.index.isin(core.NOT_REPORTED) & (s.skenario != "s0")].reset_index()
    d["Skenario"] = d.skenario.map(lambda k: core.SCENARIOS[k]["judul"])
    d["terbaik"] = d["name"].isin(best.index)
    order = d.sort_values(["skenario", "f1"], ascending=[True, False])["varian"].tolist()
    bars = alt.Chart(d).mark_bar(height=16).encode(
        x=alt.X("f1:Q", title="F1 kelas palsu (validation, ambang 0,5)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("varian:N", sort=order, title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        color=alt.condition("datum.terbaik", alt.value(TOP), alt.value(MUDA)),
        tooltip=["Skenario", "varian", alt.Tooltip("f1:Q", format=".3f"), alt.Tooltip("precision:Q", format=".3f"),
                 alt.Tooltip("recall:Q", format=".3f"), alt.Tooltip("pr_auc:Q", format=".3f"), "n_seed"])
    rule = alt.Chart(pd.DataFrame({"x": [base.f1]})).mark_rule(color=PALSU, strokeDash=[6, 4], size=2).encode(x="x:Q")
    text = bars.mark_text(align="left", dx=4, fontSize=12).encode(text=alt.Text("f1:Q", format=".3f"),
                                                                    color=alt.value(ABU))
    st.altair_chart((bars + text + rule).properties(height=26 * len(d)), width="stretch")
    st.caption(f"Garis putus oranye = baseline v2 ({num(base.f1)}). Batang gelap = terbaik per skenario. "
               f"Varian dengan beberapa seed memakai rata-rata seed. {NOTE_VAL}")

    st.info("**Ringkasan temuan.** Baseline LR terlalu banyak menandai lowongan di ambang 0,5 (recall tinggi, "
            "precision rendah), sehingga varian yang menaikkan precision memberi F1 lebih tinggi. Kelima skenario "
            "punya varian di atas baseline: BoW (S1), teks saja (S2), oversampling sinonim (S3), SVM terkalibrasi "
            "(S4), dan ensemble tahap final (S5) yang menggabungkan model lintas skenario (S2 teks saja, S3 oversampling "
            "sinonim, S4 SVM, S4 DistilBERT, S5 XGBoost). **Soft voting (tahap final)** adalah model terpilih: F1 0,884 "
            "di validation dan 0,874 di test set (87 dari 101 lowongan palsu ditemukan, 11 salah alarm). Stacking "
            "(tahap final) mencatat F1 0,884 di validation dan 0,866 di test set. Lihat halaman **Evaluasi akhir** untuk "
            "rincian test set.")


# --------------------------------------------------------------------------- halaman: cek lowongan

FORM_KEYS = ["title", "company_profile", "description", "requirements", "benefits", "employment_type",
             "required_experience", "required_education", "industry", "function", "location", "salary_range",
             "department", "telecommuting", "has_company_logo", "has_questions"]


def _fill(label: int):
    """Isi form dengan satu lowongan acak dari validation set (label diketahui)."""
    val = split("val")
    row = val[val[LABEL] == label].sample(1, random_state=np.random.randint(1_000_000)).iloc[0]
    for k in FORM_KEYS:
        v = row[k]
        st.session_state[f"f_{k}"] = bool(v) if k in ("telecommuting", "has_company_logo", "has_questions") \
            else ("" if pd.isna(v) else str(v))
    st.session_state["f_truth"] = "palsu" if label else "asli"


def _clear():
    for k in FORM_KEYS:
        st.session_state[f"f_{k}"] = False if k in ("telecommuting", "has_company_logo", "has_questions") else ""
    st.session_state["f_truth"] = None


@st.cache_data
def _options(col: str) -> list[str]:
    return [""] + sorted(split("train")[col].dropna().astype(str).unique().tolist())


def page_cek():
    st.title("Cek lowongan")
    st.caption("Isi atau tempel isi lowongan. Kolom yang kosong dianggap tidak diisi, sama seperti di dataset.")

    s = summ()
    c1, c2 = st.columns([3, 2])
    key = c1.selectbox("Model (varian terbaik tiap skenario)", list(core.DEMO_MODELS),
                       format_func=lambda k: core.DEMO_MODELS[k][0],
                       help="Resep sama dengan notebook pemilik skenario, di-fit di data train (seed 42). "
                            "Ensemble tahap final memakai DistilBERT sehingga terlalu berat untuk server gratis.")
    tuned = float(s.loc[key, "thr_tuned"]) if key in s.index else core.THRESHOLD
    thr_mode = c2.radio("Ambang keputusan", ["0,5 (perbandingan utama)", f"hasil tuning validation ({num(tuned, 3)})"],
                        horizontal=True)
    thr = core.THRESHOLD if thr_mode.startswith("0,5") else tuned

    b = st.columns([1, 1, 1, 3])
    b[0].button("Contoh asli", on_click=_fill, args=(0,), icon=":material/check_circle:",
                help="Lowongan asli acak dari validation set")
    b[1].button("Contoh palsu", on_click=_fill, args=(1,), icon=":material/report:",
                help="Lowongan palsu acak dari validation set")
    b[2].button("Kosongkan", on_click=_clear, icon=":material/delete:")

    with st.form("lowongan"):
        l, r = st.columns([3, 2], gap="large")
        with l:
            st.text_input("Judul lowongan (title)", key="f_title")
            st.text_area("Profil perusahaan (company_profile)", key="f_company_profile", height=90)
            st.text_area("Deskripsi (description)", key="f_description", height=150)
            st.text_area("Persyaratan (requirements)", key="f_requirements", height=90)
            st.text_area("Benefit (benefits)", key="f_benefits", height=70)
        with r:
            st.selectbox("Jenis pekerjaan", _options("employment_type"), key="f_employment_type")
            st.selectbox("Pengalaman", _options("required_experience"), key="f_required_experience")
            st.selectbox("Pendidikan", _options("required_education"), key="f_required_education")
            st.selectbox("Industri", _options("industry"), key="f_industry")
            st.selectbox("Fungsi", _options("function"), key="f_function")
            st.text_input("Lokasi (format dataset: negara, wilayah, kota)", key="f_location", placeholder="US, NY, New York")
            st.text_input("Rentang gaji (salary_range)", key="f_salary_range", placeholder="40000-60000")
            st.text_input("Departemen", key="f_department")
            st.checkbox("Punya logo perusahaan", key="f_has_company_logo")
            st.checkbox("Ada pertanyaan screening", key="f_has_questions")
            st.checkbox("Kerja jarak jauh (telecommuting)", key="f_telecommuting")
        go = st.form_submit_button("Periksa lowongan", type="primary", icon=":material/search:")

    if not go:
        return
    form = {k: st.session_state.get(f"f_{k}", "") for k in FORM_KEYS}
    if not any(str(form[k]).strip() for k in core.TEXT_COLS):
        st.warning("Isi minimal satu kolom teks (judul, profil, deskripsi, persyaratan, atau benefit).")
        return

    m = model(key)
    row = core.to_frame(form)
    p = float(m.predict_proba(row)[0, 1])
    fake = p >= thr

    st.divider()
    a, b2 = st.columns([1, 2], gap="large")
    with a:
        if fake:
            st.error(f"**Terindikasi PALSU** · probabilitas {pct(p)}", icon=":material/report:")
        else:
            st.success(f"**Kemungkinan ASLI** · probabilitas palsu {pct(p)}", icon=":material/check_circle:")
        st.progress(min(max(p, 0.0), 1.0))
        st.caption(f"Ambang {num(thr, 3)} · model {core.DEMO_MODELS[key][0]}")
        truth = st.session_state.get("f_truth")
        if truth:
            st.caption(f"Label sebenarnya contoh ini: **{truth}** (dari validation set).")
        mv = app_val_f1(key)
        st.caption(f"Model aplikasi ini di validation @0,5: F1 {num(mv['f1'])}, precision {num(mv['precision'])}, "
                   f"recall {num(mv['recall'])}.")
        if key in s.index and abs(mv["f1"] - s.loc[key, "f1"]) > 0.001:
            st.caption(f"Angka resmi di results/ (dijalankan pemilik skenario): F1 {num(s.loc[key, 'f1'])}. "
                       "Selisih berasal dari fit ulang di komputer ini; dugaan: model topik LDA (n_jobs=-1) "
                       "tidak identik antar komputer.")
    with b2:
        if core.is_stack(m):
            mem = core.explain_members(m, row)
            st.markdown("**Suara tiap anggota ensemble**")
            contrib_chart(mem, "kontribusi ke meta-model (bobot × logit probabilitas anggota)")
            st.caption("Probabilitas anggota: " + "; ".join(f"{f} {pct(q)}" for f, q in zip(mem.fitur, mem.probabilitas)))
            st.markdown("**Fitur yang paling menentukan (anggota SVM, bobot meta terbesar)**")
        else:
            st.markdown("**Fitur yang paling menentukan**")
        contrib_chart(core.explain(m, row), "kontribusi ke skor (positif = mendorong ke palsu)")
        st.caption("Kontribusi = nilai fitur × koefisien model linear (teks, tabular, dan topik).")

    st.markdown("**Topik LDA dominan di lowongan ini**")
    tp = core.topics(m, row)
    if tp is None:
        st.caption("Model ini tidak memakai fitur topik (S2 · teks saja), jadi distribusi topik tidak ditampilkan.")
    else:
        tp["porsi"] = tp.porsi.map(pct)
        st.dataframe(tp, hide_index=True, width="stretch")
        st.caption("Distribusi 30 topik LDA (dilatih di data train) adalah bagian fitur baseline v2.")


def contrib_chart(ex: pd.DataFrame, title: str):
    ex = ex.assign(arah=np.where(ex.kontribusi > 0, "ke palsu", "ke asli"))
    ch = alt.Chart(ex).mark_bar().encode(
        x=alt.X("kontribusi:Q", title=title),
        y=alt.Y("fitur:N", sort=alt.EncodingSortField("kontribusi", op="sum", order="descending"), title=None,
                axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        color=alt.Color("arah:N", scale=alt.Scale(domain=["ke palsu", "ke asli"], range=[PALSU, ASLI]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["fitur", alt.Tooltip("kontribusi:Q", format=".3f")])
    st.altair_chart(ch.properties(height=34 * len(ex) + 40), width="stretch")


# --------------------------------------------------------------------------- halaman: hasil skenario

def page_skenario():
    st.title("Hasil per skenario")
    s = summ()
    sc = st.segmented_control("Skenario", list(core.SCENARIOS), default="s1",
                              format_func=lambda k: core.SCENARIOS[k]["judul"].split(" · ")[0] + " · "
                              + core.SCENARIOS[k]["judul"].split(" · ")[1])
    if sc is None:
        return
    info = core.SCENARIOS[sc]
    st.subheader(info["judul"])
    a, b = st.columns([2, 3])
    a.markdown(f"**PIC:** {info['pic']}  \n**Faktor yang diubah:** {info['faktor']}  \n"
               f"**Pembanding:** {info['baseline']}")
    b.markdown(f"**Hipotesis.** {info['hipotesis']}  \n"
               "Tiap varian mengubah tepat satu komponen baseline, jadi selisih hasil bisa dikaitkan ke faktor itu.")

    t = core.scenario_table(s, sc)
    if len(t) <= 1:
        st.warning("Belum ada hasil untuk skenario ini di results/.")
        return
    best = t.drop(core.BASELINE_NAME).drop(index=list(core.NOT_REPORTED), errors="ignore").iloc[0]
    verdict = "lebih baik" if best.delta_f1 > 0 else "tidak lebih baik"
    st.success(f"Varian terbaik: **{best.varian}**, F1 {num(best.f1)} ({best.delta_f1:+.3f} vs baseline, "
               f"{verdict}).".replace("+0.", "+0,").replace("-0.", "−0,"))

    show = t[["varian"] + core.METRICS + ["f1_std", "n_seed", "f1_tuned", "thr_tuned", "delta_f1"]].rename(columns={
        "varian": "Varian", "f1": "F1", "precision": "Precision", "recall": "Recall", "pr_auc": "PR-AUC",
        "mcc": "MCC", "f1_std": "± std F1", "n_seed": "Seed", "f1_tuned": "F1 @tuned", "thr_tuned": "Ambang tuned",
        "delta_f1": "Δ F1"})
    st.dataframe(show.style.format({c: "{:.3f}" for c in show.columns if c not in ("Varian", "Seed")}, na_rep="–")
                 .apply(lambda r: ["font-weight: bold" if r.name == best.name else "" for _ in r], axis=1),
                 width="stretch")
    st.caption("Rata-rata antar seed, ambang 0,5. F1 @tuned memakai ambang terbaik di validation (dilaporkan terpisah). "
               + NOTE_VAL)
    if sc == "s5":
        st.caption("Kandidat dasar (SVM, NB) hanya bahan ensemble Stage 1, bukan varian S5 yang dilaporkan. "
                   "Soft voting tahap final menggabungkan S2 teks saja, S3 oversampling sinonim, S4 SVM, "
                   "S4 DistilBERT, dan S5 XGBoost. Stacking tahap final memakai S1 Bag of Words sebagai pengganti "
                   "S2 teks saja, sedangkan Cascade tahap final memakai SVM → DistilBERT.")

    st.markdown("#### Grafik perbandingan")
    metric = st.radio("Metrik", core.METRICS, horizontal=True, format_func=core.METRIC_LABEL.get)
    d = t.reset_index()
    d["jenis"] = np.where(d.name == core.BASELINE_NAME, "baseline", np.where(d.name == best.name, "terbaik", "varian"))
    ch = alt.Chart(d).mark_bar().encode(
        x=alt.X(f"{metric}:Q", title=core.METRIC_LABEL[metric], scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("varian:N", sort=d.sort_values(metric, ascending=False)["varian"].tolist(), title=None,
                axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        color=alt.Color("jenis:N", scale=alt.Scale(domain=["terbaik", "varian", "baseline"], range=[TOP, MUDA, ABU]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["varian", alt.Tooltip(f"{metric}:Q", format=".3f")])
    txt = ch.mark_text(align="left", dx=4).encode(text=alt.Text(f"{metric}:Q", format=".3f"), color=alt.value(ABU))
    st.altair_chart((ch + txt).properties(height=34 * len(d) + 40), width="stretch")

    st.markdown("#### Kurva precision–recall dan confusion matrix")
    names = [n for n in t.index if val_pred(n) is not None]
    default = [n for n in [best.name, core.BASELINE_NAME] if n in names]
    pick = st.multiselect("Varian", names, default=default, format_func=lambda n: t.loc[n, "varian"])
    y = y_val()
    if pick:
        from sklearn.metrics import precision_recall_curve
        curves = []
        for n in pick:
            pr, rc, _ = precision_recall_curve(y, val_pred(n))
            curves.append(pd.DataFrame({"recall": rc, "precision": pr, "varian": t.loc[n, "varian"]}))
        cv = alt.Chart(pd.concat(curves)).mark_line().encode(
            x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("varian:N", scale=alt.Scale(scheme="tableau10"),
                            legend=alt.Legend(title=None, orient="bottom", labelLimit=320)))
        l, r = st.columns([3, 2], gap="large")
        l.altair_chart(cv.properties(height=360), width="stretch")
        with r:
            n = st.selectbox("Confusion matrix untuk", pick, format_func=lambda n: t.loc[n, "varian"])
            use_t = st.toggle(f"Pakai ambang hasil tuning ({num(t.loc[n, 'thr_tuned'], 3)})")
            thr = float(t.loc[n, "thr_tuned"]) if use_t else core.THRESHOLD
            cm = core.confusion(y, val_pred(n), thr)
            st.dataframe(pd.DataFrame({"Prediksi asli": [cm["tn"], cm["fn"]], "Prediksi palsu": [cm["fp"], cm["tp"]]},
                                      index=["Asli (sebenarnya)", "Palsu (sebenarnya)"]), width="stretch")
            st.caption(f"{cm['tp']} dari {cm['tp'] + cm['fn']} lowongan palsu ditemukan; "
                       f"{cm['fp']} lowongan asli salah ditandai.")
        st.caption("Kurva dan confusion matrix dari prediksi validation seed 42 (preds/*_val.npy).")


# --------------------------------------------------------------------------- halaman: evaluasi akhir (test set)

def page_evaluasi_akhir():
    st.title("Evaluasi akhir (test set)")
    st.caption("Hasil evaluasi pada test set untuk seluruh varian yang dilaporkan. " + NOTE_TEST)
    st.caption("Evaluasi dijalankan ulang setelah S3 menambah oversampling sinonim. Pada run pertama (S3 masih SMOTE), "
               "F1 test Soft voting 0,851 dan Stacking 0,881. Test set sudah pernah dilihat, jadi skor ini tidak "
               "sepenuhnya netral.")

    ts = test_summ()
    base = ts.loc[core.BASELINE_NAME]
    top_test = ts.iloc[0]
    val_pick = ts.loc["s5_final_vote"] if "s5_final_vote" in ts.index else top_test

    c = st.columns(4)
    c[0].metric("Test set", "2.369", "101 palsu (4,3%)", delta_color="off")
    c[1].metric("F1 baseline v2 (test)", num(base.f1),
                f"precision {num(base.precision, 2)}, recall {num(base.recall, 2)}", delta_color="off")
    c[2].metric(f"Terpilih di val: {val_pick.varian}", num(val_pick.f1),
                f"{val_pick.delta_f1:+.3f} vs baseline".replace(".", ","))
    c[3].metric(f"F1 test tertinggi: {top_test.varian}", num(top_test.f1),
                f"{top_test.delta_f1:+.3f} vs baseline".replace(".", ","))

    st.subheader("Perbandingan F1 validation vs F1 test")
    d = ts.reset_index()
    d["Skenario"] = d.skenario.map(lambda k: core.SCENARIOS[k]["judul"] if k in core.SCENARIOS else "S0 · Baseline")
    long = d.melt(id_vars=["name", "varian", "Skenario"], value_vars=["f1_val", "f1"],
                  var_name="split", value_name="nilai")
    long["split"] = long["split"].map({"f1_val": "Validation", "f1": "Test"})
    order = d["varian"].tolist()
    ch = alt.Chart(long).mark_bar().encode(
        x=alt.X("nilai:Q", title="F1 kelas palsu (ambang 0,5)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("varian:N", sort=order, title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        yOffset="split:N",
        color=alt.Color("split:N", scale=alt.Scale(domain=["Test", "Validation"], range=[TOP, MUDA]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Skenario", "varian", "split", alt.Tooltip("nilai:Q", format=".3f")],
    )
    st.altair_chart(ch.properties(height=28 * len(d) + 30), width="stretch")

    st.subheader("Tabel metrik test set semua varian")
    show = ts[["varian"] + core.METRICS + ["f1_val", "f1_tuned", "thr_tuned", "tp", "fp", "delta_f1"]].rename(columns={
        "varian": "Varian", "f1": "F1 test", "precision": "Precision", "recall": "Recall", "pr_auc": "PR-AUC",
        "mcc": "MCC", "f1_val": "F1 val", "f1_tuned": "F1 @tuned", "thr_tuned": "Ambang val",
        "tp": "Palsu ditemukan", "fp": "Salah alarm", "delta_f1": "Δ F1 vs base"})
    st.dataframe(show.style.format({c: "{:.3f}" for c in show.columns if c not in ("Varian", "Palsu ditemukan", "Salah alarm")},
                                   na_rep="–")
                 .apply(lambda r: ["font-weight: bold" if r.name == top_test.name else "" for _ in r], axis=1),
                 width="stretch")
    st.caption("Ambang val adalah ambang hasil tuning pada validation set yang diterapkan ke test set.")

    st.markdown("#### Kurva precision–recall dan confusion matrix (test set)")
    names = [n for n in ts.index if test_pred(n) is not None]
    default = [n for n in ["s5_final_stack", "s5_final_vote", "s4_svm", core.BASELINE_NAME] if n in names]
    pick = st.multiselect("Varian", names, default=default, format_func=lambda n: ts.loc[n, "varian"])
    y = y_test()
    if pick:
        from sklearn.metrics import precision_recall_curve
        curves = []
        for n in pick:
            pr, rc, _ = precision_recall_curve(y, test_pred(n))
            curves.append(pd.DataFrame({"recall": rc, "precision": pr, "varian": ts.loc[n, "varian"]}))
        cv = alt.Chart(pd.concat(curves)).mark_line().encode(
            x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("varian:N", scale=alt.Scale(scheme="tableau10"),
                            legend=alt.Legend(title=None, orient="bottom", labelLimit=320)))
        l, r = st.columns([3, 2], gap="large")
        l.altair_chart(cv.properties(height=360), width="stretch")
        with r:
            n = st.selectbox("Confusion matrix (test) untuk", pick, format_func=lambda n: ts.loc[n, "varian"])
            use_t = st.toggle(f"Pakai ambang hasil tuning val ({num(ts.loc[n, 'thr_tuned'], 3)})")
            thr = float(ts.loc[n, "thr_tuned"]) if use_t else core.THRESHOLD
            cm = core.confusion(y, test_pred(n), thr)
            st.dataframe(pd.DataFrame({"Prediksi asli": [cm["tn"], cm["fn"]], "Prediksi palsu": [cm["fp"], cm["tp"]]},
                                      index=["Asli (sebenarnya)", "Palsu (sebenarnya)"]), width="stretch")
            st.caption(f"{cm['tp']} dari {cm['tp'] + cm['fn']} lowongan palsu ditemukan; "
                       f"{cm['fp']} lowongan asli salah ditandai.")

    st.divider()
    st.subheader("Interpretasi model (SHAP & LIME) dan analisis kesalahan")
    t_shap, t_lime, t_err = st.tabs(["SHAP (global)", "LIME (contoh lokal)", "Analisis kesalahan"])

    with t_shap:
        porsi = core.load_report_table("shap_porsi.csv")
        fitur = core.load_report_table("shap_fitur.csv")
        if porsi is not None and fitur is not None:
            porsi = porsi.rename(columns={porsi.columns[0]: "modalitas"})
            pm = porsi.melt(id_vars="modalitas", var_name="model", value_name="porsi")
            st.markdown("**Porsi kontribusi modalitas (SHAP absolut)**")
            ch_p = alt.Chart(pm).mark_bar().encode(
                x=alt.X("porsi:Q", axis=alt.Axis(format="%"), title="Porsi kontribusi"),
                y=alt.Y("model:N", title=None),
                color=alt.Color("modalitas:N", scale=alt.Scale(domain=["teks", "tabular", "topik"],
                                                               range=[TOP, PALSU, MUDA]),
                                legend=alt.Legend(title=None, orient="bottom")),
                tooltip=["model", "modalitas", alt.Tooltip("porsi:Q", format=".1%")],
            )
            st.altair_chart(ch_p.properties(height=130), width="stretch")

            fitur = fitur.rename(columns={fitur.columns[0]: "model"})
            mod = st.radio("Model SHAP", fitur["model"].unique().tolist(), horizontal=True)
            df_f = fitur[fitur["model"] == mod].copy()
            ch_f = alt.Chart(df_f).mark_bar().encode(
                x=alt.X("shap:Q", title="Rata-rata |SHAP|"),
                y=alt.Y("fitur:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False)),
                color=alt.Color("arah:N", scale=alt.Scale(domain=["palsu", "asli"], range=[PALSU, ASLI]),
                                legend=alt.Legend(title="Mendorong ke", orient="bottom")),
                tooltip=["fitur", alt.Tooltip("shap:Q", format=".4f"), "arah"],
            )
            st.altair_chart(ch_f.properties(height=28 * len(df_f) + 30), width="stretch")
            st.caption("Sumber: evaluasi akhir (test set). Fitur teks menyumbang porsi terbesar (~58–63%), "
                       "diikuti tabular (~20–35%) dan topik LDA (~7–16%).")

    with t_lime:
        lime = core.load_report_table("lime_contoh.csv")
        if lime is not None:
            kasus_list = lime["kasus"].unique().tolist()
            pilih = st.selectbox("Pilih contoh kasus test set", kasus_list)
            sub = lime[lime["kasus"] == pilih].copy()
            judul = sub["judul"].iloc[0]
            p_fin = float(sub["p_final"].iloc[0])
            st.caption(f"Judul lowongan: **{judul}** · probabilitas palsu model terpilih (Soft voting tahap final): "
                       f"**{pct(p_fin)}**")
            sub["arah"] = np.where(sub["bobot"] > 0, "ke palsu", "ke asli")
            ch_l = alt.Chart(sub).mark_bar().encode(
                x=alt.X("bobot:Q", title="Bobot kata LIME (positif = mendorong ke palsu)"),
                y=alt.Y("kata:N", sort=alt.EncodingSortField("bobot", op="sum", order="descending"), title=None),
                color=alt.Color("arah:N", scale=alt.Scale(domain=["ke palsu", "ke asli"], range=[PALSU, ASLI]),
                                legend=alt.Legend(title=None, orient="bottom")),
                tooltip=["kata", alt.Tooltip("bobot:Q", format=".4f")],
            )
            st.altair_chart(ch_l.properties(height=32 * len(sub) + 30), width="stretch")

    with t_err:
        ciri = core.load_report_table("ciri_kesalahan.csv")
        daftar = core.load_report_table("daftar_kesalahan.csv")
        if ciri is not None:
            st.markdown("**Ringkasan ciri prediksi (model terpilih: Soft voting tahap final di test set)**")
            c_show = ciri.rename(columns={
                "hasil": "Kategori", "n": "Jumlah", "profil_kosong": "Profil kosong",
                "punya_logo": "Punya logo", "ada_pertanyaan": "Ada pertanyaan",
                "gaji_terisi": "Gaji terisi", "median_kata": "Median kata",
                "punya_kembaran": "Punya kembaran", "median_prob": "Median prob",
            })
            st.dataframe(c_show.style.format({
                "Profil kosong": "{:.1%}", "Punya logo": "{:.1%}", "Ada pertanyaan": "{:.1%}",
                "Gaji terisi": "{:.1%}", "Punya kembaran": "{:.1%}",
                "Median kata": "{:.0f}", "Median prob": "{:.3f}",
            }), hide_index=True, width="stretch")
            st.caption("Lowongan asli yang salah ditandai (salah alarm) umumnya sangat singkat (median 100 kata), "
                       "82% tanpa profil perusahaan, dan hanya 27% punya logo — mirip pola lowongan palsu.")
        if daftar is not None:
            st.markdown(f"**Daftar {len(daftar)} kasus kesalahan di test set**")
            jenis = st.radio("Filter kesalahan", ["Semua", "palsu lolos", "salah alarm"], horizontal=True)
            df_e = daftar if jenis == "Semua" else daftar[daftar["hasil"] == jenis]
            e_show = df_e[["job_id", "hasil", "title", "industry", "function", "has_company_logo", "kata", "p"]].rename(
                columns={"job_id": "ID", "hasil": "Kesalahan", "title": "Judul", "industry": "Industri",
                         "function": "Fungsi", "has_company_logo": "Logo", "kata": "Kata", "p": "Prob palsu"})
            st.dataframe(e_show.style.format({"Prob palsu": "{:.3f}"}), hide_index=True, width="stretch")


# --------------------------------------------------------------------------- halaman: McNemar

def page_mcnemar():
    st.title("Uji McNemar")
    st.caption("Apakah selisih dua varian nyata atau hanya kebetulan? Uji eksak (binomial) "
               "pada lowongan yang diprediksi berbeda oleh kedua varian, ambang 0,5.")
    split_mode = st.radio("Split evaluasi", ["Validation set", "Test set"], horizontal=True)
    is_test = split_mode == "Test set"
    s = test_summ() if is_test else summ()
    pred_fn = test_pred if is_test else val_pred
    y = y_test() if is_test else y_val()

    names = [n for n in s.sort_values("f1", ascending=False).index if pred_fn(n) is not None]
    lab = lambda n: f"{s.loc[n, 'varian']} ({n})"  # noqa: E731
    def_a = "s5_final_stack" if (is_test and "s5_final_stack" in names) else ("s5_final_vote" if "s5_final_vote" in names else names[0])
    def_b = "s4_svm" if "s4_svm" in names else names[min(1, len(names) - 1)]
    c = st.columns(2)
    a = c[0].selectbox("Varian A", names, index=names.index(def_a), format_func=lab)
    b = c[1].selectbox("Varian B", names, index=names.index(def_b), format_func=lab)
    if a == b:
        st.warning("Pilih dua varian yang berbeda.")
        return
    r = core.mcnemar(y, pred_fn(a), pred_fn(b))
    m = st.columns(3)
    m[0].metric("Hanya A yang benar", r["only_a"])
    m[1].metric("Hanya B yang benar", r["only_b"])
    m[2].metric("p-value", f"{r['p']:.4f}".replace(".", ","))
    if r["p"] < 0.05:
        st.success(f"Berbeda signifikan (p < 0,05). Yang lebih sering benar: "
                   f"**{s.loc[a if r['only_a'] > r['only_b'] else b, 'varian']}**.")
    else:
        st.info("Belum berbeda signifikan (p ≥ 0,05): kedua varian dilaporkan setara.")
    st.dataframe(pd.DataFrame({"B benar": [r["both"], r["only_b"]], "B salah": [r["only_a"], r["neither"]]},
                              index=["A benar", "A salah"]), width="content")
    st.caption(f"Prediksi {'test' if is_test else 'validation'} seed 42. " + (NOTE_TEST if is_test else NOTE_VAL))


# --------------------------------------------------------------------------- halaman: data & EDA

def page_eda():
    st.title("Data dan EDA")
    st.caption("EMSCAD (Kaggle “Real or Fake: Fake Job Posting Prediction”, Vidros et al., 2017): 17.880 lowongan × "
               "18 kolom, 866 palsu (4,84%). Setelah dedup title + description: 15.787 lowongan (673 palsu).")
    sp = pd.DataFrame([{"Split": n, "Lowongan": len(split(n)), "Palsu": int(split(n)[LABEL].sum())}
                       for n in ("train", "val", "test")])
    sp["% palsu"] = (sp.Palsu / sp.Lowongan).map(pct)
    st.dataframe(sp, hide_index=True)
    st.caption("Split stratified 70/15/15 (random_state 42); 5-fold di train untuk prediksi OOF.")

    tr = split("train").copy()
    tr["kelas"] = np.where(tr[LABEL] == 1, "palsu", "asli")
    color = alt.Color("kelas:N", scale=alt.Scale(domain=["asli", "palsu"], range=[ASLI, PALSU]),
                      legend=alt.Legend(title=None, orient="bottom"))

    st.subheader("Kelengkapan per kelas (data train)")
    feats = {"company_profile kosong": tr.company_profile.isna(), "punya logo perusahaan": tr.has_company_logo == 1,
             "salary_range terisi": tr.salary_range.notna(), "requirements kosong": tr.requirements.isna(),
             "ada pertanyaan screening": tr.has_questions == 1}
    rows = [{"ciri": k, "kelas": c, "persen": float(v[tr.kelas == c].mean())} for k, v in feats.items()
            for c in ("asli", "palsu")]
    ch = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        x=alt.X("persen:Q", axis=alt.Axis(format="%"), title=None), y=alt.Y("kelas:N", title=None, axis=None),
        row=alt.Row("ciri:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")), color=color,
        tooltip=["ciri", "kelas", alt.Tooltip("persen:Q", format=".1%")])
    st.altair_chart(ch.properties(height=40), width="content")

    l, r = st.columns(2, gap="large")
    with l:
        st.subheader("Tingkat palsu per industri")
        g = tr.groupby("industry")[LABEL].agg(["mean", "size"]).query("size >= 30").nlargest(10, "mean").reset_index()
        st.altair_chart(alt.Chart(g).mark_bar(color=PALSU).encode(
            x=alt.X("mean:Q", axis=alt.Axis(format="%"), title="% lowongan palsu"),
            y=alt.Y("industry:N", sort="-x", title=None),
            tooltip=["industry", alt.Tooltip("mean:Q", format=".1%"), alt.Tooltip("size:Q", title="jumlah")]),
            width="stretch")
        st.caption("Industri dengan minimal 30 lowongan di data train.")
    with r:
        st.subheader("Panjang teks")
        tr["kata"] = tr[core.TEXT_COLS].fillna("").astype(str).agg(" ".join, axis=1).str.split().str.len()
        st.altair_chart(alt.Chart(tr).mark_boxplot(extent="min-max", size=40).encode(
            x=alt.X("kelas:N", title=None), y=alt.Y("kata:Q", title="jumlah kata (5 kolom teks)",
                                                    scale=alt.Scale(type="symlog")), color=color),
            width="stretch")
        med = tr.groupby("kelas")["kata"].median()
        st.caption(f"Median {med['palsu']:.0f} kata (palsu) vs {med['asli']:.0f} kata (asli): lowongan palsu lebih pendek.")

    st.info("Temuan lain dari notebook 01 dan 01b: placeholder email 2,2× dan telepon 3,7× lebih sering di lowongan "
            "palsu; kata khas palsu: *data entry, work from home, earn, cash, administrative*; topik kerja rumahan dan "
            "administrasi mendominasi lowongan palsu (LDA, k = 30).")


# --------------------------------------------------------------------------- navigasi

pages = [
    st.Page(page_ringkasan, title="Ringkasan", icon=":material/dashboard:", url_path="ringkasan", default=True),
    st.Page(page_cek, title="Cek lowongan", icon=":material/search:", url_path="cek"),
    st.Page(page_skenario, title="Hasil per skenario", icon=":material/science:", url_path="skenario"),
    st.Page(page_evaluasi_akhir, title="Evaluasi akhir", icon=":material/fact_check:", url_path="evaluasi"),
    st.Page(page_mcnemar, title="Uji McNemar", icon=":material/compare_arrows:", url_path="mcnemar"),
    st.Page(page_eda, title="Data dan EDA", icon=":material/bar_chart:", url_path="eda"),
]
with st.sidebar:
    st.markdown("**Kelompok 5 · FP Data Mining**")
    st.caption("Pemilihan model pada validation set; evaluasi akhir pada test set.")
st.navigation(pages).run()
