"""Menyiapkan cloudflare/public/index.html dari app/static/studio.html (Plotly lewat CDN, bukan file lokal).

Pakai:  python scripts/build_studio.py && python scripts/build_cloudflare.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "app" / "static" / "studio.html").read_text(encoding="utf-8")
old = '<script src="/static/vendor/plotly.min.js"></script>'
if src.count(old) != 1:
    raise SystemExit("Tag Plotly lokal tidak ditemukan di studio.html; jalankan scripts/build_studio.py dulu.")
out = ROOT / "cloudflare" / "public"
out.mkdir(parents=True, exist_ok=True)
(out / "index.html").write_text(src.replace(old, '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'), encoding="utf-8")
print("ditulis", (out / "index.html").relative_to(ROOT))
