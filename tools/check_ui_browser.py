"""Optional Chromium check of the Workshop: design a driver, train it for a moment, and watch its lap.

Install requirements-ui-qa.lock and Playwright Chromium first. The offline
default test command does not need a browser. Pictures stay under artifacts/.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from threading import Thread
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import participant_ui as ui

WIDTHS = {"phone": 390, "tablet": 800, "desktop": 1440}
SHORT_TRAINING = {"steps": 64, "teacher_rounds": 0, "n_envs": 2, "rollout_length": 8}


def check() -> None:
    try:
        from playwright.sync_api import expect, sync_playwright
    except ImportError as exc:
        raise SystemExit("Install requirements-ui-qa.lock for this optional browser check") from exc
    output = ui.ROOT / "artifacts" / "ui-polish"
    output.mkdir(parents=True, exist_ok=True)
    server = ui.ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    name = f"browser-check-{uuid4().hex[:8]}"
    problems: list[str] = []

    def photograph(screen: str) -> None:
        for size, width in WIDTHS.items():
            page.set_viewport_size({"width": width, "height": 1000})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{screen} is too wide on a {size}"
            page.screenshot(path=str(output / f"{screen}-{size}.png"), full_page=True)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            page = browser.new_page(reduced_motion="reduce")
            page.on("pageerror", lambda error: problems.append(str(error)))
            page.on("console", lambda message: problems.append(message.text) if message.type == "error" else None)
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.get_by_role("link", name="New driver").click()

            sensors = page.locator("#sensors .sensor")
            expect(sensors.first).to_be_visible()
            count = sensors.count()
            page.locator("#add-sensor").click()
            expect(sensors).to_have_count(count + 1)
            expect(page.locator("#start")).to_be_enabled()
            before = page.locator("#angles").input_value()
            sensors.last.press("ArrowLeft")
            assert page.locator("#angles").input_value() != before, "a sensor must turn with the arrow keys"
            page.locator("#remove-sensor").click()
            expect(sensors).to_have_count(count)
            page.get_by_role("button", name="Careful").click()
            expect(page.get_by_role("button", name="Careful")).to_have_attribute("aria-pressed", "true")
            page.locator("#name").fill(name)
            page.get_by_text("Advanced", exact=True).first.click()
            for field, value in SHORT_TRAINING.items():
                page.locator(f"#{field}").fill(str(value))
            photograph("design")

            page.locator("#start").click()
            expect(page.locator("#driver-status")).to_contain_text("Trained for", timeout=90_000)
            page.get_by_role("button", name="Speed", exact=True).click()  # No lap ends in a training this short.
            expect(page.locator("#chart .line")).to_be_visible()
            photograph("driver")
            page.get_by_role("link", name="Workshop").click()
            expect(page.get_by_role("link", name=name)).to_be_visible()
            photograph("garage")

            page.get_by_role("link", name=name).click()
            page.get_by_role("link", name="Watch its best lap").first.click()
            expect(page.locator("#track-facts")).to_contain_text("km/h", timeout=60_000)
            page.screenshot(path=str(output / "lap.png"))
            browser.close()
    finally:
        ui._stop_and_wait(ui.PROCESS)
        server.shutdown()
        server.server_close()
        shutil.rmtree(ui.RUNS / name, ignore_errors=True)
    assert not problems, problems
    print(f"The Workshop works; pictures are in {output}")


if __name__ == "__main__":
    check()
