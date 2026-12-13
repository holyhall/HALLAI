"""Exercise the UI and isolated supervisor on an actual short USD-M campaign."""

import json
import time
from pathlib import Path

import psutil
from playwright.sync_api import sync_playwright

from hall import store
from hall.cli import URL, api

ROOT = Path(__file__).resolve().parents[1]


def until(fn, seconds=180):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        result = fn()
        if result:
            return result
        time.sleep(0.25)
    raise TimeoutError("Не выполнено условие приёмки")


def main():
    before = {r["id"] for r in api("/campaigns")["items"]}
    if any(r["state"] in ("running", "queued") for r in api("/jobs")):
        raise RuntimeError("Приёмка с перезапуском требует свободной очереди")
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 920}, locale="ru-RU")
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URL)
        page.locator("nav").get_by_role(
            "button", name="Автономное исследование"
        ).click()
        page.get_by_role("button", name="Новая кампания").click()
        page.get_by_label("Профиль", exact=True).select_option("Smoke")
        page.get_by_label("Начало UTC", exact=True).fill("2022-01-01")
        page.get_by_label("Конец UTC", exact=False).fill("2022-01-07")
        page.get_by_role("button", name="Запустить кампанию").click()
        job = until(
            lambda: next(
                (r["id"] for r in api("/campaigns")["items"] if r["id"] not in before),
                None,
            )
        )
        url = "/campaigns/" + job

        def detail():
            return api(url)

        until(lambda: detail()["clock"].get("pid"))
        page.get_by_role("button", name="Пауза", exact=True).click()
        until(lambda: detail()["state"] == "paused")
        page.get_by_role("button", name="Продолжить", exact=True).click()
        until(lambda: detail().get("stage") == "benchmark")
        # Kill only this station's worker, verifying PID identity via command line.
        hb = store.read(store.STATE / "heartbeat.json")
        proc = psutil.Process(hb["pid"])
        assert "hall.worker" in proc.cmdline() and detail()["state"] == "running"
        proc.kill()
        newpid = until(
            lambda: (
                h["pid"]
                if (h := store.read(store.STATE / "heartbeat.json"))["pid"] != hb["pid"]
                else 0
            )
        )
        until(lambda: detail()["state"] in ("completed", "failed"), 300)
        d = detail()
        assert (
            d["state"] == "completed" and not d["errors"] and len(d["results"]) == 27
        ), (d["state"], d.get("error"), d.get("errors"))
        assert d["reports"][-1] == "report" and len(d["reports"]) == 8
        page.goto(URL + "/?campaign=" + job)
        page.get_by_text("Преимущество не подтверждено", exact=True).wait_for()
        page.get_by_label("Область оценки").select_option("walk")
        assert page.get_by_role("cell", name="Отбор / 42", exact=True).count() == 0
        with page.expect_download() as downloaded:
            page.locator('a[href$="/report/html"]').click()
        assert downloaded.value.suggested_filename.endswith(".html")
        page.get_by_role(
            "heading", name="Автономное исследование"
        ).scroll_into_view_if_needed()
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path=str(ROOT / "docs/screenshots/campaign.png"))
        page.set_viewport_size({"width": 850, "height": 768})
        assert page.get_by_role("heading", name="Автономное исследование").is_visible()
        assert not errors, errors
        browser.close()
    out = {
        "id": job,
        "snapshot": d["snapshot"],
        "coverage": d["quality"],
        "results": len(d["results"]),
        "stages": d["reports"],
        "ranking": d["ranking"],
        "benchmark": d["benchmark"],
        "clock": d["clock"],
        "old_worker": hb["pid"],
        "new_worker": newpid,
        "holdout_accessed": bool(d["holdout_result"]),
        "browser_errors": errors,
    }
    store.save(store.STATE / "campaign-acceptance.json", out)
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "id",
                    "snapshot",
                    "results",
                    "stages",
                    "old_worker",
                    "new_worker",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
