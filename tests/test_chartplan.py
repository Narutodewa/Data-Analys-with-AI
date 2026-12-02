import pytest

from app import chartplan


def test_guess_purpose():
    assert chartplan.guess_purpose("ingin lihat tren penjualan") == "trend"
    assert chartplan.guess_purpose("cari anomali") == "problems"
    assert chartplan.guess_purpose("faktor yang memengaruhi") == "predict"
    assert chartplan.guess_purpose("") == "overview"


@pytest.mark.parametrize("purpose", list(chartplan.PURPOSES))
def test_plan_every_purpose_has_reasons_and_next(sample_ds, purpose):
    r = chartplan.plan(sample_ds.df, purpose, target="pendapatan")
    assert r["charts"] and all(c["why"] for c in r["charts"])
    assert r["next"] and all("why" in n and "tab" in n for n in r["next"])


def test_trend_prefills_timeseries_and_prefers_revenue_measure(sample_ds):
    r = chartplan.plan(sample_ds.df, "trend")
    step = next(n for n in r["next"] if n.get("engine") == "timeseries")
    assert step["params"]["date"] == "tanggal" and step["params"]["value"] == "pendapatan"


def test_plan_explains_when_columns_missing():
    import pandas as pd
    r = chartplan.plan(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), "trend")
    assert r["notes"] and not r["charts"]


def test_purpose_endpoints(client):
    d = client.post("/api/sample").json()["datasets"][0]["id"]
    assert len(client.get("/api/purposes").json()["purposes"]) == 7
    r = client.post(f"/api/datasets/{d}/purpose", json={"text": "lihat tren"}).json()
    assert r["purpose"]["id"] == "trend" and r["dataset"]["meta"]["purpose"]["id"] == "trend"
    p = client.post(f"/api/datasets/{d}/chart-plan", json={}).json()  # memakai tujuan tersimpan
    assert p["purpose"] == "trend"
