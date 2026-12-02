"""Rencana grafik berdasarkan TUJUAN data: pilih diagram yang tepat + alasan + langkah lanjutan yang siap dijalankan."""
from __future__ import annotations

import pandas as pd

from .charts import build_chart
from .utils import infer_kind

PURPOSES = {
    "overview": {"label": "Memahami isi data", "desc": "Gambaran awal: sebaran tiap kolom dan hubungan umum."},
    "compare": {"label": "Membandingkan kelompok", "desc": "Mana kategori yang tertinggi/terendah, apakah bedanya nyata."},
    "trend": {"label": "Melihat tren waktu", "desc": "Naik/turun, musiman, dan perkiraan ke depan."},
    "relation": {"label": "Hubungan antar variabel", "desc": "Kolom mana yang saling berkaitan."},
    "composition": {"label": "Komposisi / proporsi", "desc": "Bagian tiap kategori terhadap total."},
    "problems": {"label": "Mencari masalah / anomali", "desc": "Nilai janggal, kosong, dan sebaran tidak wajar."},
    "predict": {"label": "Prediksi / faktor berpengaruh", "desc": "Apa yang memengaruhi satu kolom target."},
}
KEYWORDS = [
    ("trend", ("tren", "waktu", "bulan", "tahun", "musim", "ramal", "forecast", "naik", "turun")),
    ("predict", ("prediksi", "faktor", "pengaruh", "penyebab", "target", "memprediksi")),
    ("problems", ("masalah", "anomali", "janggal", "aneh", "outlier", "kotor", "kosong", "error")),
    ("compare", ("bandingkan", "banding", "per wilayah", "per kategori", "tertinggi", "terendah", "terbaik", "terburuk", "vs")),
    ("composition", ("komposisi", "proporsi", "persentase", "pangsa", "porsi", "share")),
    ("relation", ("hubungan", "korelasi", "berkaitan", "terkait")),
]


MEASURE_HINTS = ("pendapatan", "revenue", "omzet", "penjualan", "sales", "total", "amount", "nilai", "profit", "laba", "harga", "price")


def guess_purpose(text: str | None) -> str:
    q = (text or "").lower()
    for key, words in KEYWORDS:
        if any(w in q for w in words):
            return key
    return "overview"


def _profile(df: pd.DataFrame) -> dict:
    kinds = {c: infer_kind(df[c]) for c in df.columns}
    nums = [c for c, k in kinds.items() if k == "numeric"]
    cats = [c for c, k in kinds.items() if k == "categorical" and 2 <= df[c].nunique() <= 25]
    dts = [c for c, k in kinds.items() if k == "datetime"]
    return {"kinds": kinds, "nums": nums, "cats": cats, "dts": dts}


def _best_pair(df, nums):
    if len(nums) < 2:
        return None
    c = df[nums].apply(pd.to_numeric, errors="coerce").corr(method="spearman").abs()
    best, pair = -1, None
    for i, a in enumerate(nums):
        for b in nums[i + 1:]:
            v = c.loc[a, b]
            if pd.notna(v) and v > best:
                best, pair = v, (a, b)
    return pair


def plan(df: pd.DataFrame, purpose: str, measure=None, group=None, date=None, target=None) -> dict:
    if purpose not in PURPOSES:
        purpose = "overview"
    p = _profile(df)
    nums, cats, dts = p["nums"], p["cats"], p["dts"]
    pick = lambda v, opts: v if v in df.columns else (opts[0] if opts else None)
    hint = [c for h in MEASURE_HINTS for c in nums if h in str(c).lower()]
    measure, group, date = pick(measure, hint + nums), pick(group, cats), pick(date, dts)
    target = pick(target, nums or cats)
    specs: list[tuple[dict, str]] = []  # (spec, alasan)
    miss: list[str] = []

    if purpose == "overview":
        for c in nums[:3]:
            specs.append(({"type": "histogram", "x": c}, f"Histogram dipakai untuk melihat bentuk sebaran '{c}' (miring, bergerombol, ada pencilan)."))
        for c in cats[:2]:
            specs.append(({"type": "bar", "x": c, "agg": "count"}, f"Diagram batang menghitung jumlah baris per '{c}' agar terlihat kategori dominan."))
        if date and measure:
            specs.append(({"type": "line", "x": date, "y": measure, "agg": "sum"}, f"Garis menunjukkan perubahan '{measure}' dari waktu ke waktu."))
        if len(nums) >= 2:
            specs.append(({"type": "heatmap"}, "Peta panas korelasi: sekali lihat kolom mana yang berkaitan."))
    elif purpose == "compare":
        if not (group and measure):
            miss.append("Butuh minimal 1 kolom kategori (2–25 nilai) dan 1 kolom angka.")
        else:
            specs.append(({"type": "bar", "x": group, "y": measure, "agg": "sum"}, f"Batang jumlah '{measure}' per '{group}': bagus untuk membandingkan besaran total antar kelompok."))
            specs.append(({"type": "bar", "x": group, "y": measure, "agg": "mean"}, "Rata-rata menghindari bias kelompok yang barisnya lebih banyak; bandingkan dengan total."))
            specs.append(({"type": "box", "x": group, "y": measure}, "Boxplot memperlihatkan sebaran & pencilan tiap kelompok, bukan hanya rata-rata."))
            for g in [c for c in cats if c != group][:1]:
                specs.append(({"type": "bar", "x": g, "y": measure, "agg": "mean"}, f"Perbandingan sudut pandang lain: rata-rata '{measure}' per '{g}'."))
    elif purpose == "trend":
        if not (date and measure):
            miss.append("Butuh kolom tanggal/waktu dan kolom angka. Jika tanggal tersimpan sebagai teks, ubah dulu di tab Cleaning/Transformasi.")
        else:
            specs.append(({"type": "line", "x": date, "y": measure, "agg": "sum"}, f"Garis total '{measure}' menurut '{date}' adalah bentuk standar untuk tren."))
            specs.append(({"type": "line", "x": date, "y": measure, "agg": "mean"}, "Rata-rata menunjukkan tren tanpa terpengaruh jumlah transaksi per periode."))
            if len(nums) > 1:
                o = [c for c in nums if c != measure][0]
                specs.append(({"type": "line", "x": date, "y": o, "agg": "sum"}, f"Tren kolom pembanding '{o}' untuk melihat apakah bergerak searah."))
    elif purpose == "relation":
        pr = _best_pair(df, nums)
        if pr:
            specs.append(({"type": "scatter", "x": pr[0], "y": pr[1], "color": group}, f"Sebar titik '{pr[0]}' vs '{pr[1]}' (pasangan dengan korelasi peringkat tertinggi): bentuk hubungan terlihat langsung."))
            specs.append(({"type": "heatmap"}, "Peta panas korelasi untuk semua pasangan angka."))
            rest = [c for c in nums if c not in pr]
            if rest:
                specs.append(({"type": "scatter", "x": pr[0], "y": rest[0], "color": group}, f"Pasangan lain: '{pr[0]}' vs '{rest[0]}'."))
        else:
            miss.append("Butuh minimal 2 kolom angka.")
        if group and measure:
            specs.append(({"type": "box", "x": group, "y": measure}, f"Hubungan kategori–angka: apakah '{measure}' berbeda antar '{group}'."))
    elif purpose == "composition":
        if group and measure:
            specs.append(({"type": "pie", "x": group, "y": measure, "agg": "sum"}, f"Donat/pai porsi '{measure}' per '{group}'. Efektif bila kategori sedikit (≤6)."))
            specs.append(({"type": "bar", "x": group, "y": measure, "agg": "sum"}, "Batang berurutan lebih mudah dibaca untuk banyak kategori."))
        elif cats:
            specs.append(({"type": "pie", "x": cats[0], "agg": "count"}, f"Porsi jumlah baris per '{cats[0]}'."))
        else:
            miss.append("Butuh kolom kategori.")
    elif purpose == "problems":
        for c in nums[:3]:
            specs.append(({"type": "box", "x": None, "y": c}, f"Boxplot '{c}': titik di luar kumis adalah kandidat pencilan."))
        for c in nums[:2]:
            specs.append(({"type": "histogram", "x": c}, f"Histogram '{c}': ekor panjang atau puncak ganda menandakan campuran data atau salah input."))
        if len(nums) >= 2:
            pr = _best_pair(df, nums)
            specs.append(({"type": "scatter", "x": pr[0], "y": pr[1]}, "Sebar titik: titik yang jauh dari pola adalah anomali multivariat."))
    elif purpose == "predict":
        if not target:
            miss.append("Pilih kolom target (yang ingin dijelaskan/diprediksi).")
        else:
            specs.append(({"type": "histogram" if target in nums else "bar", "x": target, "agg": "count"}, f"Lihat sebaran target '{target}' dulu: miring/tidak seimbang memengaruhi pilihan model."))
            others = [c for c in nums if c != target]
            if target in nums and others:
                cor = df[[target] + others].apply(pd.to_numeric, errors="coerce").corr(method="spearman")[target].drop(target).abs().sort_values(ascending=False)
                for c in list(cor.index)[:2]:
                    specs.append(({"type": "scatter", "x": c, "y": target, "color": group}, f"'{c}' termasuk kolom dengan korelasi tertinggi ke '{target}' (indikasi awal, bukan sebab-akibat)."))
            if target in nums and group:
                specs.append(({"type": "box", "x": group, "y": target}, f"Apakah '{target}' berbeda antar '{group}'."))

    charts = []
    for spec, why in specs[:8]:
        try:
            ch = build_chart(df, spec)
            ch["why"] = why
            ch["spec"] = spec
            charts.append(ch)
        except Exception:
            continue
    if not charts and not miss:
        miss.append("Data ini belum cocok untuk tujuan tersebut.")
    return {"purpose": purpose, "label": PURPOSES[purpose]["label"], "chosen": {"measure": measure, "group": group, "date": date, "target": target},
            "options": {"measures": nums, "groups": cats, "dates": dts, "targets": nums + cats}, "charts": charts, "notes": miss,
            "next": next_steps(purpose, measure, group, date, target)}


def next_steps(purpose, measure, group, date, target) -> list[dict]:
    """Alur kerja yang disarankan setelah melihat grafik; tiap langkah bisa diklik untuk langsung dijalankan."""
    clean = {"label": "Bersihkan data dulu", "why": "Nilai kosong/pencilan mengubah grafik dan hasil statistik.", "tab": "clean"}
    out = {
        "overview": [clean, {"label": "Cari temuan terverifikasi", "why": "Uji statistik menyaring pola yang nyata dari kebetulan.", "tab": "ml", "engine": "insights", "params": {}},
                     {"label": "Tentukan tujuan yang lebih spesifik", "why": "Pilih tujuan lain (tren, bandingkan, prediksi) untuk grafik yang lebih terarah.", "tab": "charts"}],
        "compare": [{"label": "Uji apakah beda antar kelompok nyata", "why": "Selisih rata-rata bisa kebetulan; uji Kruskal/Mann-Whitney + FDR.", "tab": "ml", "engine": "insights", "params": {}},
                    {"label": "Hitung pivot", "why": "Angka pasti per kelompok untuk laporan.", "tab": "pivot"}, clean],
        "trend": [{"label": "Analisis deret waktu & ramalan", "why": "Tren signifikan? musiman? titik perubahan? ramalan dibanding baseline.", "tab": "ml", "engine": "timeseries", "params": {k: v for k, v in {"date": date, "value": measure, "agg": "sum"}.items() if v}}, clean,
                  {"label": "Tanya AI tentang tren", "why": "Minta penjelasan hasil dalam bahasa sehari-hari.", "tab": "ask"}],
        "relation": [{"label": "Uji hubungan secara statistik", "why": "Spearman/MI + koreksi FDR; menandai hubungan non-linear.", "tab": "ml", "engine": "insights", "params": {}},
                     {"label": "Cari faktor berpengaruh (model)", "why": "Permutation importance menunjukkan variabel paling berperan.", "tab": "ml", "engine": "predict", "params": {"target": measure} if measure else {}}],
        "composition": [{"label": "Pivot untuk angka pastinya", "why": "Tabel persentase per kategori.", "tab": "pivot"}, clean],
        "problems": [{"label": "Tinjau masalah di Cleaning", "why": "Pilih hapus/isi/biarkan per masalah.", "tab": "clean"},
                     {"label": "Deteksi anomali multivariat", "why": "Menangkap baris janggal yang tidak ekstrem per kolom.", "tab": "ml", "engine": "anomalies", "params": {}},
                     {"label": "Pindai data pribadi (PII)", "why": "Hindari membagikan data sensitif.", "tab": "ml", "engine": "pii", "params": {}}],
        "predict": [clean, {"label": "Jalankan model & faktor berpengaruh", "why": "Dengan validasi silang, baseline, dan cek kebocoran data.", "tab": "ml", "engine": "predict", "params": {"target": target} if target else {}},
                    {"label": "Segmentasi untuk model per kelompok", "why": "Kadang kelompok berbeda perlu penjelasan berbeda.", "tab": "ml", "engine": "segment", "params": {}}],
    }
    return out[purpose]
