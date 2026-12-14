import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app import ai
from app.main import app

ROOT = Path(__file__).resolve().parent.parent
c = TestClient(app)


def _ds(rows, cols):
    return {"name": "t", "cols": cols, "rows": [{"_id": i, **r} for i, r in enumerate(rows)]}


def test_pages_served():
    assert c.get("/").status_code == 200 and "Analis Data" in c.get("/").text
    assert c.get("/classic").status_code == 200


def test_build_studio_is_reproducible_and_has_hooks(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_studio.py")], check=True, cwd=ROOT)
    h = (ROOT / "app/static/studio.html").read_text(encoding="utf-8")
    for hook in ("vMLX", "/api/ml/inline", "/api/llm", "serverIngest", "b-folder"):
        assert hook in h
    assert "Claude" not in h


def test_llm_proxy_uses_complete(monkeypatch):
    monkeypatch.setattr(ai, "complete", lambda system, msgs, mt=0, *a, **k: "halo " + msgs[0]["content"])
    assert c.post("/api/llm", json={"prompt": "dunia"}).json()["text"] == "halo dunia"


def test_impute_and_fuzzy_inline():
    rows = [{"a": float(i), "b": float(i * 2) if i % 9 else None, "k": "Jakarta" if i % 5 else "Jakrta"} for i in range(60)]
    d = _ds(rows, ["a", "b", "k"])
    r = c.post("/api/ml/inline", json={"engine": "impute", "dataset": d, "params": {"column": "b"}}).json()
    assert r["actions"][0]["type"] == "fill_values" and len(r["actions"][0]["values"]) == 7
    r = c.post("/api/ml/inline", json={"engine": "fuzzy", "dataset": d, "params": {"column": "k"}}).json()
    assert r["actions"][0]["type"] == "rename_values" and r["actions"][0]["mapping"]["Jakrta"] == "Jakarta"


def test_merge_and_segment_labels():
    a = _ds([{"id": i, "x": float(i)} for i in range(30)], ["id", "x"])
    b = _ds([{"id": i, "y": i * 2} for i in range(30)], ["id", "y"])
    m = c.post("/api/merge/inline", json={"left": a, "right": b, "left_on": "id", "right_on": "id"}).json()
    assert "y" in m["cols"] and "x" in m["cols"] and len(m["rows"]) == 30
    r = c.post("/api/ml/inline", json={"engine": "segment", "dataset": a, "params": {"apply": True}}).json()
    assert len(r["labels"]) == 30


def test_ingest_inline_sqlite(tmp_path):
    import sqlite3
    p = tmp_path / "x.db"
    con = sqlite3.connect(p)
    con.execute("create table t(a int, b text)")
    con.executemany("insert into t values(?,?)", [(i, "x") for i in range(5)])
    con.commit()
    con.close()
    r = c.post("/api/ingest/inline", files=[("files", ("x.db", p.read_bytes()))]).json()
    assert r["datasets"] and len(r["datasets"][0]["rows"]) == 5


def test_ai_config_endpoint_removed_and_status_flags_ml():
    assert c.post("/api/ai/config", json={"api_key": "x"}).status_code in (404, 405)
    assert c.get("/api/ai/status").json()["ml"] is True


def test_dotenv_loader(tmp_path, monkeypatch):
    from app import ai
    f = tmp_path / ".env"
    f.write_text('# komentar\nTEST_KEY_A="abc"\nTEST_KEY_B=def\n', encoding="utf-8")
    monkeypatch.delenv("TEST_KEY_A", raising=False)
    monkeypatch.delenv("TEST_KEY_B", raising=False)
    monkeypatch.setenv("TEST_KEY_B", "sudah_ada")
    ai._load_dotenv(str(f))
    import os
    assert os.environ["TEST_KEY_A"] == "abc" and os.environ["TEST_KEY_B"] == "sudah_ada"
    monkeypatch.delenv("TEST_KEY_A", raising=False)


def test_studio_has_ai_chart_box_and_no_settings():
    h = (ROOT / "app/static/studio.html").read_text(encoding="utf-8")
    assert "aiChartBox" in h and "/api/ai/config" not in h and "aicfg" not in h


def test_studio_has_autosave():
    h = (ROOT / "app/static/studio.html").read_text(encoding="utf-8")
    assert "indexedDB" in h and "savebar" in h and "Pulihkan" in h
