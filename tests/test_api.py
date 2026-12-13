import pytest
from fastapi.testclient import TestClient

from hall import data, store, worker
from hall.service import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    for k, p in {
        "ROOT": tmp_path,
        "DATA": tmp_path / "data",
        "STATE": tmp_path / ".state",
        "RUNS": tmp_path / "runs",
    }.items():
        monkeypatch.setattr(store, k, p)
    monkeypatch.setenv("HALL_NO_WORKER", "1")
    with TestClient(app) as c:
        c.headers.update({"x-hall-client": "local"})
        yield c


def test_api_flow(client):
    c = client
    assert c.get("/api/health").json()["mode"] == "paper"
    assert (
        c.post(
            "/api/sources/fixture", json={}, headers={"origin": "https://example.org"}
        ).status_code
        == 403
    )
    assert c.post("/api/sources/archive", json={"symbol": "XYZ"}).status_code == 422
    r = c.post(
        "/api/datasets/import",
        files={"file": ("a.csv", data.synthetic())},
        data={"symbol": "SYNTH", "step": 60},
    )
    assert r.status_code == 200, r.text
    worker.run_one(worker.claim())
    ds = c.get("/api/datasets").json()[0]
    assert len(c.get("/api/bars/" + ds["id"] + "?limit=20").json()) == 20
    job = c.post("/api/train", json={"dataset": ds["id"], "model": "Ridge"}).json()[
        "id"
    ]
    worker.run_one(worker.claim())
    report = c.get("/api/runs/" + job).json()
    assert report["holdout"] == "locked"
    assert c.get("/api/runs/" + job + "/export/html").status_code == 200
    events = c.get("/api/jobs/" + job + "/events").json()
    assert len(events) >= 3
    assert (
        c.get(f"/api/jobs/{job}/events?after={events[0]['seq']}").json() == events[1:]
    )
    bt = c.post("/api/backtests", json={"run": job}).json()["id"]
    worker.run_one(worker.claim())
    assert c.get("/api/runs/" + bt).json()["mode"] == "PAPER"
    assert "origin" in c.get("/api/runs/" + bt + "/export/csv").text


def test_import_errors(client):
    r = client.post(
        "/api/datasets/import",
        files={"file": ("a.py", b"print(0)")},
        data={"symbol": "TEST"},
    )
    assert r.status_code == 422
    assert (
        client.post(
            "/api/sources/fixture", headers={"x-hall-client": ""}, json={}
        ).status_code
        == 403
    )
    assert client.get("/api/datasets/does-not-exist").status_code == 404
    assert client.get("/api/health", headers={"host": "example.org"}).status_code == 400


def test_no_trade_routes():
    assert not any(
        word in p
        for p in app.openapi()["paths"]
        for word in ("wallet", "order", "sign", "withdraw")
    )


def test_cache_eviction_preserves_reimport(client):
    c = client
    f = {"file": ("synthetic.csv", data.synthetic())}
    job = c.post(
        "/api/datasets/import",
        files=f,
        data={"symbol": "TEST", "step": 60, "synthetic": "true"},
    ).json()["id"]
    worker.run_one(worker.claim())
    item = c.get("/api/cache").json()[0]
    assert (
        c.post("/api/cache/" + item["id"], json={"confirm": False}).status_code == 422
    )
    assert c.post("/api/cache/" + item["id"], json={"confirm": True}).status_code == 200
    assert c.get("/api/cache").json() == []
    cloned = c.post("/api/jobs/" + job + "/duplicate", json={}).json()["id"]
    worker.run_one(worker.claim())
    assert c.get("/api/jobs?state=completed&limit=1").json()[0]["id"] == cloned
    dataset = c.get("/api/datasets").json()[0]
    assert dataset["source"] == "fixture-file"
    coverage = c.get("/api/datasets/" + dataset["id"] + "/coverage").json()
    assert sum(d["rows"] for d in coverage) == dataset["rows"]


def test_scheduled_event_csv_without_actual(client):
    content = b"event_id,category,first_seen_at,scheduled_at,published_at,actual,source_url\nx,fixture,2024-01-01T10:00Z,2024-01-01T12:00Z,,,https://example.org\n"
    assert client.post(
        "/api/events/file", files={"file": ("events.csv", content)}
    ).json() == {"added": 1}
    item = client.get("/api/events").json()[0]
    assert item["actual"] is None and item["published_at"] is None
