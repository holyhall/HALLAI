from hall import data, store, study


def test_retrieval_and_events(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setattr(store, "STATE", tmp_path / "state")
    monkeypatch.setattr(store, "RUNS", tmp_path / "runs")
    store.init()
    m = data.ingest(data.synthetic(), source="fixture", symbol="TEST", step=60)
    c = {"dataset": m["id"], "cutoff": m["start"] + 60000}
    a = study.analogues(c)
    assert a["matches"]
    for row in a["matches"]:
        assert row["outcome_at"] < a["cutoff"] - 31 * 60
    # Appending later observations cannot change earlier search results.
    n = data.ingest(data.synthetic(2000), source="fixture", symbol="TEST", step=60)
    b = study.analogues({**c, "dataset": n["id"]})
    assert b["matches"] == a["matches"]
    study.add_events(
        [
            {
                "event_id": "test",
                "category": "fixture",
                "first_seen_at": "2024-01-01T00:00Z",
                "published_at": "2024-01-01T01:00Z",
                "actual": "1",
                "source_url": "https://example.org",
            }
        ]
    )
    assert not study.events_at(1704067199)
    assert study.events_at(1704067201)[0]["actual"] is None
    assert study.events_at(1704070900)[0]["actual"] == "1"
