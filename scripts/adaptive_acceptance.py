"""Run a real short local campaign and crash only its verified research process tree."""

import json
import time

import psutil
from playwright.sync_api import sync_playwright

from hall import store
from hall.campaign import folder, read_or
from hall.cli import URL, api
from scripts.campaign_acceptance import until


def main():
    before = {r["id"] for r in api("/campaigns")["items"]}

    def busy():
        return [
            r
            for r in api("/jobs")
            if r["state"] in ("running", "queued", "pausing", "cancelling")
        ]

    assert not busy(), "Для контролируемого сбоя требуется свободная станция"
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(locale="ru-RU", viewport={"width": 1440, "height": 920})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URL + "/?campaign=5d0e57ad0a044426")
        curve = page.get_by_label("График trial, fold и seed")
        curve.locator("option").nth(22).wait_for(state="attached")
        ids = curve.locator("option").evaluate_all("(xs)=>xs.map(x=>x.value)")
        a = next(x for x in ids if "_f2_" in x)
        b = next(x for x in ids if "_f3_" in x)
        curve.select_option(a)
        page.get_by_label("Сравнить trial").select_option(b)
        page.get_by_text("Различаются окно оценки", exact=False).wait_for()
        page.locator("nav").get_by_role("button", name="Обзор", exact=True).click()
        page.get_by_label("Выбранный исторический снимок").wait_for()
        page.get_by_role("heading", name="Активная кампания").wait_for()
        page.locator("nav").get_by_role(
            "button", name="Автономное исследование"
        ).click()
        page.get_by_role("button", name="Night Adaptive — 6 часов").wait_for()
        page.get_by_role("button", name="Новая кампания").click()
        page.get_by_label("Профиль", exact=True).select_option("Adaptive Custom")
        page.get_by_label("Бюджет, часы").fill(".10")
        page.get_by_role("button", name="Запустить кампанию").click()
        job = until(
            lambda: next(
                (r["id"] for r in api("/campaigns")["items"] if r["id"] not in before),
                None,
            )
        )
        dest = folder(job)

        def detail():
            return api("/campaigns/" + job)

        first = until(lambda: read_or(dest / "clock.json", {}).get("deadline"))
        page.get_by_role("button", name="Пауза", exact=True).click()
        until(lambda: detail()["state"] == "paused")
        page.get_by_role("button", name="Продолжить", exact=True).click()
        page.get_by_role("heading", name="Научный прогресс").wait_for()
        browser.close()
        closed = time.time()

    # Find a durable neural epoch. Freeze just this test child while recording its cursor.
    def checkpoint():
        state = read_or(dest / "progress.json", {})
        key = state.get("active")
        live = state.get("live") or {}
        if (
            not key
            or live.get("epoch", 0) < 1
            or not (dest / "trials" / key / "checkpoint.pt").is_file()
        ):
            return False
        proc = psutil.Process(store.read(store.STATE / "heartbeat.json")["pid"])
        assert "hall.worker" in proc.cmdline()
        children = [
            c
            for c in proc.children(recursive=True)
            if {"hall.campaign", job}.issubset(c.cmdline())
        ]
        if not children:
            return False
        actual = children[-1]
        actual.suspend()
        try:
            state = store.read(dest / "progress.json")
            if (
                state.get("active") != key
                or state.get("pending", {}).get("spec", {}).get("id") != key
            ):
                actual.resume()
                return False
            assert [(r["id"], r["state"]) for r in busy()] == [(job, "running")]
            cursor = state["live"]["global_step"]
            pid = proc.pid
            proc.kill()
            actual.kill()
            return key, cursor, pid
        except BaseException:
            if actual.is_running():
                actual.resume()
            raise

    key, cursor, old = until(checkpoint, 120)
    new = until(
        lambda: (
            p
            if (p := store.read(store.STATE / "heartbeat.json")["pid"]) != old
            else None
        )
    )
    until(
        lambda: any(
            r["kind"] == "resume"
            and r["body"].get("trial_id") == key
            and r["body"]["step"] >= cursor
            for r in api("/jobs/" + job + "/events")
        ),
        75,
    )

    def finished():
        d = detail()
        if d["state"] == "failed":
            raise RuntimeError(d["error"])
        return d if d["state"] == "completed" else False

    d = until(finished, 380)
    assert not d["errors"] and not errors, (d["errors"], errors)
    ids = [r["task"] for r in d["results"]]
    transitions = [x for x in d["decisions"] if x["spec"]["parent"]]
    assert (
        len(set(ids)) == len(ids)
        and key in ids
        and transitions
        and d["clock"]["deadline"] == first
    )
    assert (
        d["holdout_result"] is None
        and d["reports"][-1] == "report"
        and not (dest / "holdout.json").exists()
    )
    assert any(
        r["kind"] == "epoch" and r["created"] > closed
        for r in api("/jobs/" + job + "/events")
    )
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URL + "/?campaign=" + job)
        page.get_by_role("heading", name="Научный прогресс").wait_for()
        with page.expect_download() as downloaded:
            page.locator('a[href$="/report/html"]').click()
        assert downloaded.value.suggested_filename.endswith(".html")
        browser.close()
    assert not errors, errors
    result = {
        "id": job,
        "reason": d["stop_reason"],
        "state": d["state"],
        "results": len(ids),
        "decisions": len(d["decisions"]),
        "example": transitions[0],
        "old_worker": old,
        "new_worker": new,
        "restored_trial": key,
        "checkpoint_step": cursor,
        "browser_closed": closed,
        "browser_errors": errors,
        "clock": d["clock"],
        "benchmark": d["benchmark"],
        "snapshot": d["snapshot"],
        "coverage": d["quality"],
        "holdout": d["holdout"],
        "verdict": d["verdict"],
        "reports": d["reports"],
    }
    store.save(store.STATE / "adaptive-acceptance.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "id",
                    "reason",
                    "results",
                    "old_worker",
                    "new_worker",
                    "checkpoint_step",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
