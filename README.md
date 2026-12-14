# 📊 Data Analyst with AI

Aplikasi web untuk analisis data yang bisa dipakai **dengan atau tanpa AI**: masukkan data (terstruktur maupun tidak), bersihkan dengan kontrol penuh, jelajahi, lalu biarkan aplikasi (dan AI) mencari masalah serta membuat visual otomatis.

> *English summary:* a self-hosted data-analysis web app (FastAPI + vanilla JS). Ingest CSV/Excel/JSON/SQL/images, interactively clean data (delete / fill mean / edit manually), run EDA, get auto-recommended charts, and chat with your data using Claude or any OpenAI-compatible model. Works fully offline without an API key.

## Fitur

| Fitur | Isi |
|---|---|
| **1. Memasukkan data** | CSV/TSV/TXT, Excel (semua sheet), JSON & JSON Lines (**NoSQL**: field bersarang di-flatten + skema & cakupan field), SQL dump & SQLite, Parquet, teks bebas, **gambar** (fitur visual: ukuran, kecerahan, ketajaman, warna dominan + thumbnail), ZIP campuran, atau tempel langsung. |
| **2. Data cleaning interaktif** | Deteksi otomatis: nilai kosong, duplikat, outlier (IQR), angka tersimpan sebagai teks (`$250`, `1,200`), penulisan tidak konsisten, kolom konstan. Tiap masalah punya tombol: **hapus**, **isi rata-rata / median / modus / nilai tertentu**, **batasi (winsorize)**, **edit manual** per sel, atau **biarkan**. Ada tombol "terapkan semua rekomendasi" dan **undo** tiap langkah. |
| **3. EDA** | Ringkasan baris/kolom/kosong/duplikat, profil tiap kolom (statistik, distribusi, top nilai), korelasi, dan diagram otomatis. |
| **4. Rekomendasi & visual otomatis** | *Punya masalah?* tulis pertanyaan → diagram yang relevan. *Belum tahu masalahnya?* kosongkan → aplikasi mencari korelasi kuat, tren waktu, perbedaan antar segmen, distribusi miring, outlier, data tidak seimbang. |
| **5. Tanya AI** | Tanya data dalam bahasa natural; AI membalas penjelasan + diagram + kueri (top-N, total per grup) yang dijalankan aplikasi pada data penuh. Deskripsi gambar dengan model vision. |
| **6. Ala Excel/Tableau** | Tabel dengan sort/cari/edit sel, kolom rumus (`harga * jumlah`), pivot table, pembuat grafik drag-select (histogram, bar, line, scatter, box, pie, heatmap), ekspor CSV/Excel/JSON. |

### Desain AI yang aman
- AI **tidak mengeksekusi kode**. Ia hanya mengembalikan spesifikasi terstruktur (diagram/kueri) yang divalidasi lalu dijalankan backend.
- Yang dikirim ke penyedia hanya **skema + statistik ringkas** (+ 5 baris contoh, bisa dimatikan). Bukan seluruh data.
- Tanpa API key semua fitur tetap jalan lewat heuristik (`app/recommend.py`).
- Penyedia: **Anthropic** atau **OpenAI-kompatibel** (OpenAI, Ollama, LM Studio, vLLM → data bisa tetap 100% lokal).

## Menjalankan

```bash
git clone https://github.com/Narutodewa/Data-Analys-with-AI.git
cd Data-Analys-with-AI
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # opsional: isi API key
uvicorn app.main:app --reload
```
Buka <http://localhost:8000>. Klik **Data contoh** untuk mencoba (berisi masalah yang sengaja disisipkan). Antarmuka utama sama dengan versi artefak (alur 3 langkah Data → Grafik → Cerita); antarmuka lama masih ada di <http://localhost:8000/classic>.

- File `.env` dibaca otomatis saat server mulai (sudah di-`.gitignore`, jadi key tidak ikut ter-push). Tidak ada dialog pengaturan AI di antarmuka: key hanya diatur di `.env`. 
- Grafik memakai Plotly dari CDN. Untuk **offline**: `sh scripts/vendor_plotly.sh`.
- Docker: `docker build -t data-analyst . && docker run -p 8000:8000 --env-file .env data-analyst`

## Struktur

```
app/
  main.py        REST API + static files
  ingest.py      loader semua format (CSV, Excel, JSON/NoSQL, SQL, SQLite, ZIP, tempel)
  images.py      citra -> tabel fitur + thumbnail
  cleaning.py    deteksi masalah + aksi (hapus/isi/clip/normalisasi/edit manual)
  eda.py         profil kolom & korelasi
  charts.py      spesifikasi sederhana -> figure Plotly
  recommend.py   mesin temuan & rekomendasi heuristik (tanpa AI)
  tables.py      paging, pivot, kueri terstruktur, kolom rumus
  ai.py          penyedia AI + prompt + validasi hasil
  static/        antarmuka (HTML/CSS/JS, tanpa build step)
tests/           pytest (backend + API)
data/            data contoh;  scripts/ pembuat data contoh & vendor Plotly
docs/ROADMAP.md  rencana pengembangan
```

## Tes
```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Batasan saat ini (jujur)
- **Satu pengguna, data di memori**: cocok untuk penggunaan lokal. Jangan diekspos ke internet tanpa autentikasi (kolom rumus memakai `DataFrame.eval` dengan daftar blokir; SQL dijalankan di SQLite memori dengan `ATTACH` diblokir).
- Dump SQL MySQL/Postgres hanya didukung seadanya (dialek SQLite). Untuk yang rumit, ekspor ke CSV.
- Format ribuan gaya Indonesia (`1.200`) tidak ditebak saat membersihkan angka-teks.
- Gambar dianalisis lewat fitur visual dasar + deskripsi AI, belum klasifikasi/deteksi objek.
- File `.xls` lama memerlukan paket `xlrd`.

Lihat [docs/ROADMAP.md](docs/ROADMAP.md) untuk rencana berikutnya.

## Lisensi
MIT

## Lapisan statistik & ML (bukan hanya LLM)

Prinsip: **mesin statistik/ML menghitung semua angka, aturan menjaga, LLM hanya menerjemahkan pertanyaan dan menarasikan hasil.** Setiap hasil memuat metode, asumsi, dan peringatan.

| Mesin | Metode |
|---|---|
| Temuan terverifikasi | Spearman, Mann-Whitney/Kruskal, chi-square + koreksi FDR (Benjamini-Hochberg), effect size, mutual information |
| Anomali | Isolation Forest, LOF, MAD (+ alasan per baris) |
| Imputasi | KNN, iteratif/MICE, catatan apakah kosong tampak acak |
| Typo kategori | fuzzy matching (rapidfuzz) |
| Deret waktu | STL, Holt-Winters, changepoint, backtest vs baseline naif |
| Segmentasi | k-means (silhouette) / HDBSCAN + PCA |
| Prediksi / faktor | AutoML ringan: CV, baseline, permutation importance, deteksi kebocoran |
| PII | regex + Luhn + nama kolom; samarkan/pseudonim |
| Teks | TF-IDF + NMF topik, sentimen berbasis leksikon (kasar) |
| Join & SQL | saran kunci join; SQL baca-saja (SQLite + authorizer) lintas dataset |
| Gambar | near-duplicate (dHash); embedding opsional (`requirements-extra.txt`) |

API: `GET /api/ml/catalog`, `POST /api/ml/run`, `POST /api/merge`. UI: tab **Analitik ML**.

**Batasan jujur:** embedding teks/gambar belum diuji end-to-end (paket berat opsional); SHAP diganti permutation importance; NER belum ada; sentimen leksikon hanya kasar; ramalan dibandingkan baseline naif dan diberi peringatan bila tidak lebih baik.

## Versi artefak (satu file HTML)

`artifact/analis-data.html` adalah salinan versi artefak Claude: berjalan sepenuhnya di browser (tanpa server Python), cocok untuk mencoba cepat. Berisi tab Pahami Data, Cleaning, EDA, Grafik & Rekomendasi (dengan pertanyaan tujuan data), Tanya AI, Transformasi, serta Pivot & Rumus. Buka langsung di browser; fitur Tanya AI dan "Tebak arti kolom dengan Claude" hanya aktif bila dibuka di claude.ai. Mesin ML (anomali multivariat, deret waktu, prediksi, dsb.) hanya ada di versi Python.


## Antarmuka utama (`/`) = artefak + mesin Python

`app/static/studio.html` **dihasilkan** dari `artifact/analis-data.html` oleh `python scripts/build_studio.py` (jangan diedit tangan; edit artefak atau `scripts/studio_patch.js`, lalu build ulang). Tambahan di versi server:

- tab **Analitik ML** (Langkah 2): anomali, segmen, deret waktu, prediksi, PII, teks, imputasi KNN/MICE, penyeragaman typo, saran join, SQL; hasilnya bisa diterapkan ke data (hapus baris, isi nilai, rename, kolom segmen, gabung) dan diurungkan;
- LLM lewat proksi server (`/api/llm`) sehingga Anthropic, Groq, OpenAI, atau Ollama bisa dipakai; atur lewat ⚙ di kiri bawah;
- format SQL, SQLite, Parquet, ZIP, dan unggah folder (gambar) dibaca server (`/api/ingest/inline`).

**Simpan otomatis:** dataset, hasil pembersihan, grafik di Cerita, dan nama dataset disimpan di IndexedDB browser pemakai (tanpa login, tidak dikirim ke server). Saat halaman dibuka lagi muncul kartu *Pulihkan*; tautan *hapus* di kiri menghapusnya. Riwayat urungkan tidak ikut disimpan. Data hanya ada di browser dan perangkat itu; membersihkan data situs menghapusnya.

Batasan: data tabel tetap disimpan di browser (server tidak menyimpan apa pun untuk antarmuka ini); mesin berbasis piksel gambar dan pembersihan sisi-server lain (mis. masking PII massal) ada di `/classic` atau lewat tab Analitik ML.


## Hosting di Cloudflare

Mesin ML memakai Python (pandas, scikit-learn), yang tidak bisa berjalan di Cloudflare Workers. Ada dua jalur:

**A. Cloudflare Workers (antarmuka + AI, tanpa tab Analitik ML).** Murah dan cepat; data tetap diproses di browser.
```bash
python scripts/build_studio.py && python scripts/build_cloudflare.py
npx wrangler secret put OPENAI_API_KEY      # key Groq/OpenAI; JANGAN ditulis di file/commit
npx wrangler deploy
```
Semua perintah dijalankan dari folder utama repo. Pengaturan model ada di `wrangler.toml` (`[vars]`). Format SQLite/Parquet/ZIP dan tab Analitik ML tidak tersedia di jalur ini.

**B. Aplikasi penuh (dengan ML) lewat Cloudflare Tunnel.** Jalankan `docker build -t analis . && docker run -p 8000:8000 --env-file .env analis` di mesin/VPS-mu, lalu `cloudflared tunnel --url http://localhost:8000` (atau tunnel bernama dengan domainmu).

**Penting bila situs bisa dibuka publik:** siapa pun yang tahu alamatnya bisa memakai kuota API key-mu. Pasang **Cloudflare Access** (gratis sampai 50 pengguna) di depan situs agar hanya akun yang kamu izinkan yang bisa masuk. Worker sudah membatasi panjang prompt dan token, tetapi itu bukan pengganti login.

**Deploy otomatis dari GitHub (Workers Builds):** hubungkan repo di dashboard Cloudflare (Worker → Settings → Builds) dengan *Root directory* kosong, *Build command* `python3 scripts/build_cloudflare.py`, *Deploy command* `npx wrangler deploy`.
