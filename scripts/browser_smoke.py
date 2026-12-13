"""Browser acceptance against a running local station. Creates short, marked fixture runs."""

import argparse
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from hall.cli import URL, api, wait

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "docs" / "screenshots"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--screens-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(
            viewport={"width": 1366, "height": 768},
            device_scale_factor=1,
            locale="ru-RU",
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URL)
        page.get_by_role("heading", name="Обзор лаборатории").wait_for()

        def nav(name):
            page.locator("nav").get_by_role("button", name=name, exact=True).click()

        def observe_job(kind, old):
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                j = next(
                    (
                        x
                        for x in api("/jobs")
                        if x["kind"] == kind and x["id"] not in old
                    ),
                    None,
                )
                if j:
                    return j["id"], wait(j["id"])
                time.sleep(0.2)
            raise AssertionError("UI did not enqueue " + kind)

        if not args.screens_only:
            nav("Центр данных")
            page.get_by_role("button", name="Файл", exact=True).click()
            page.get_by_label("Файл CSV или Parquet · до 16 МиБ").set_input_files(
                PROJECT / "tests/fixtures/synthetic-minute.csv"
            )
            page.get_by_label("Инструмент", exact=True).fill("SYNTH")
            page.get_by_label("Происхождение файла").select_option("synthetic")
            old = {x["id"] for x in api("/jobs")}
            page.get_by_role("button", name="Импортировать", exact=True).click()
            _, fixture = observe_job("import", old)
            nav("Студия обучения")
            page.get_by_label("Снимок данных").select_option(fixture["dataset"])
            page.get_by_text("Параметры обучения", exact=True).click()
            page.get_by_label("Эпохи", exact=True).fill("2")
            page.get_by_label("Вычислитель", exact=True).select_option("cpu")
            for model in ["Ridge", "HALL-TCN"]:
                page.get_by_label("Архитектура", exact=True).select_option(model)
                page.get_by_label("Вычислитель", exact=True).select_option("cpu")
                old = {x["id"] for x in api("/jobs")}
                page.get_by_role("button", name="Запустить обучение").click()
                job, result = observe_job("train", old)
                assert result["metrics"]["300"]["n"] > 0
                page.reload()
                expect(
                    page.get_by_role("heading", name="Студия обучения")
                ).to_be_visible()
            nav("Эксперименты")
            expect(page.get_by_text("Нулевой MAE", exact=True)).to_be_visible(
                timeout=15000
            )
            nav("Бэктест")
            page.get_by_label("Модель и запуск").select_option(job)
            old = {x["id"] for x in api("/jobs")}
            page.get_by_role("button", name="Запустить бэктест").click()
            sim, _ = observe_job("backtest", old)
            expect(page.get_by_label("Сохранённый результат")).to_be_visible(
                timeout=15000
            )
            page.get_by_label("Сохранённый результат").select_option(sim)
            with page.expect_download() as download:
                page.get_by_role("link", name="CSV", exact=True).click()
            assert download.value.suggested_filename == sim + ".csv"
            nav("Историческая память")
            page.get_by_role("button", name="Найти аналоги").click()
            expect(page.get_by_text("Расстояние", exact=True)).to_be_visible()
        nav("Обзор")
        btc = next(
            (
                d
                for d in api("/datasets")
                if d["source"] == "binance"
                and d["symbol"] == "BTCUSDT"
                and d["step"] == 60
            ),
            None,
        )
        if btc:
            page.get_by_label("Активный снимок").select_option(btc["id"])
        notice = page.get_by_role("button", name="Закрыть уведомление")
        if notice.is_visible():
            notice.click()
        for width, height in [(1366, 768), (1920, 1080)]:
            page.set_viewport_size({"width": width, "height": height})
            page.locator(".candles canvas").first.wait_for()
            page.wait_for_timeout(350)
            assert page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth"
            )
            page.screenshot(path=OUT / f"overview-{width}.png", full_page=True)
        for screen, name in [
            ("Рыночный терминал", "market"),
            ("Студия обучения", "studio"),
            ("Бэктест", "backtest"),
            ("Центр данных", "data"),
        ]:
            nav(screen)
            if screen == "Студия обучения":
                training = page.locator(".joblist button").filter(has_text="Обучение")
                if training.count():
                    training.first.click()
            page.wait_for_timeout(750)
            page.screenshot(path=OUT / (name + ".png"), full_page=True)
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement !== document.body")
        nav("Обзор")
        browser.close()
        if errors:
            raise AssertionError(errors)
    print("BROWSER OK", OUT)


if __name__ == "__main__":
    main()
