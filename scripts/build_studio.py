"""Membuat app/static/studio.html dari artifact/analis-data.html (UI yang sama dengan artifact Claude)
ditambah penghubung ke server Python (LLM proksi, mesin ML, baca format tambahan).

Pakai:  python scripts/build_studio.py
Setiap patch di-assert: bila artifact berubah dan patch tidak cocok, build gagal dengan pesan jelas.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "artifact" / "analis-data.html"
JS = ROOT / "scripts" / "studio_patch.js"
OUT = ROOT / "app" / "static" / "studio.html"

html = SRC.read_text(encoding="utf-8")


def sub(old: str, new: str, count: int = 1):
    global html
    n = html.count(old)
    if n != count:
        sys.exit(f"PATCH GAGAL: diharapkan {count}x, ditemukan {n}x:\n  {old[:120]!r}")
    html = html.replace(old, new)


# 1. Plotly lokal (tanpa internet); XLSX tetap CDN dengan cadangan server
sub('<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>', '<script src="/static/vendor/plotly.min.js"></script>')

# 2. Folder upload + teks drop
sub('<small>CSV · TSV · TXT · JSON/JSONL · Excel · Gambar</small>',
    '<small>CSV · TSV · TXT · JSON · Excel · SQL · SQLite · Parquet · ZIP · Gambar</small>')
sub('<div class="row"><button id="b-paste">Tempel data</button><button id="b-sample" class="primary">Data contoh</button></div>',
    '<div class="row"><button id="b-paste">Tempel data</button><button id="b-sample" class="primary">Data contoh</button></div>'
    '<div class="row"><button id="b-folder" title="Pilih satu folder (mis. folder gambar)">Unggah folder</button><input id="dirin" type="file" webkitdirectory multiple hidden></div>')
sub('accept=".csv,.tsv,.txt,.json,.jsonl,.ndjson,.xlsx,.xls,image/*"', 'accept=".csv,.tsv,.txt,.json,.jsonl,.ndjson,.xlsx,.xls,.sql,.db,.sqlite,.sqlite3,.parquet,.zip,image/*"')

# 3. Teks privasi
html, n = re.subn(r'<p class="muted">Semua pemrosesan terjadi di browser kamu\..*?</p>',
                  '<p class="muted">Data dibaca dan ditampilkan di browser. Tombol <b>Analitik ML</b> dan <b>Minta AI…</b> mengirim data atau ringkasannya ke server Python di komputermu sendiri; server meneruskan ringkasan ke LLM hanya bila kamu mengaturnya (diatur admin lewat file .env).</p>',
                  html, count=1, flags=re.S)
if n != 1:
    sys.exit("PATCH GAGAL: teks privasi tidak ditemukan")

# 4. Format tambahan lewat server
sub('''      else if(["sql","db","sqlite","parquet","zip"].includes(ext))throw new Error(`Format .${ext} butuh versi lengkap (lihat repo GitHub). Di sini: ekspor ke CSV dulu.`);''',
    '''      else if(["sql","db","sqlite","sqlite3","parquet","zip"].includes(ext)){if(!SERVER.ml)throw new Error(`Format .${ext} butuh server Python penuh. Ekspor ke CSV dulu.`);out.push(...await serverIngest([f]))}''')
sub('''        if(!window.XLSX)throw new Error("Pustaka Excel belum termuat. Periksa koneksi lalu coba lagi.");''',
    '''        if(!window.XLSX){if(!SERVER.ml)throw new Error("Pustaka Excel belum termuat. Periksa koneksi lalu coba lagi.");out.push(...await serverIngest([f]));continue}''')

# 5. Tab baru
sub('["ml","Analisis AI"],["ask","Tanya AI"]]', '["ml","Analisis AI"],["mlx","Analitik ML"],["ask","Tanya AI"]]')
sub('story:vStory,ml:vML}', 'story:vStory,ml:vML,mlx:vMLX}')

sub('let sampleFn=null,saveFn=null,uid=1;','let sampleFn=null,saveFn=null,uid=1,SERVER={ok:false,ml:false,ai:null,engines:[]};')

# 6. Chip AI
sub('  $("#aichip").innerHTML=sampleFn?"AI: <b>Claude tersedia</b> (tab Tanya AI)":"AI: mode heuristik offline";', '  aiChip();')

# 7. Boot
i = html.index("(async()=>{try{if(window.claude?.use)")
j = html.index("</script>", i)
html = html[:i] + "refreshAI();\n" + html[j:]

# 8. Sisipkan modul server sebelum boot (setelah semua fungsi/const terdefinisi), plus folder upload
patch = JS.read_text(encoding="utf-8")
patch += '''
$("#b-folder").onclick=()=>$("#dirin").click();
$("#dirin").onchange=async e=>{const f=[...e.target.files];e.target.value="";if(f.length)addSets(await readFiles(f))};
'''
sub("refreshAI();\n", patch + "\nrefreshAI();\n")

# 9. Istilah "Claude" -> "AI" (LLM bisa Anthropic/Groq/OpenAI/Ollama)
html = html.replace("Mode offline (Claude belum tersedia di tampilan ini)", "Mode offline (LLM belum diatur; isi API key di file .env)")
html = html.replace("Claude belum tersedia di tampilan ini.", "LLM belum diatur (isi API key di file .env).")
html = html.replace("Izin AI ditolak untuk halaman ini.", "Permintaan ke AI ditolak.")
html = html.replace("Gagal menghubungi Claude", "Gagal menghubungi AI")
html = re.sub(r"\bClaude\b", "AI", html)
html = html.replace("<title>AI", "<title>Analis Data") if "<title>AI" in html else html

OUT.write_text(html, encoding="utf-8")
print(f"ditulis {OUT.relative_to(ROOT)} ({len(html):,} byte)")
