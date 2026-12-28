"""Visit a Streamlit Community Cloud app and wake it if it is asleep.

Community Cloud shows a wrapper page at *.streamlit.app and runs the app in an
iframe inside it, so every frame has to be checked, not just the top page.
"""
import os
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import Error, sync_playwright

APP_URL = os.getenv("APP_URL", "https://sugarrsseennssee.streamlit.app/")
TOTAL_TIMEOUT = int(os.getenv("TOTAL_TIMEOUT", "420"))     # cold starts can be slow
UNKNOWN_TIMEOUT = int(os.getenv("UNKNOWN_TIMEOUT", "90"))  # nothing recognisable
DWELL = int(os.getenv("DWELL", "30"))                      # stay, like a visitor

WAKE = re.compile(r"get this app back up", re.I)
BOOTING = re.compile(r"in the oven|waking up|spinning up|please wait", re.I)
FATAL = re.compile(r"error running (this )?app|over its resource limits|"
                   r"you do not have access", re.I)
# An element exists only after the Python script has sent output to the browser.
RENDERED = ('[data-testid="stApp"] [data-testid="stElementContainer"], '
            '[data-testid="stApp"] [data-testid="element-container"]')
OUT = Path("wake-debug")
logs = []


def log(message):
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    logs.append(line)


def frame_text(frame):
    try:
        return frame.locator("body").inner_text(timeout=2000)
    except Error:
        return ""


def inspect(page):
    """Return (state, frame). States: awake, asleep, booting, error, unknown."""
    booting = False
    for frame in page.frames:
        try:
            button = frame.get_by_role("button", name=WAKE)
            if button.count() and button.first.is_visible():
                return "asleep", frame
            if frame.locator('[data-testid="stException"]').count():
                return "error", frame
            if frame.locator(RENDERED).count():
                return "awake", frame
        except Error:
            continue  # frame navigated or detached; check again next round
        text = frame_text(frame)
        if FATAL.search(text):
            return "error", frame
        booting = booting or bool(BOOTING.search(text))
    return ("booting" if booting else "unknown"), None


def save_debug(page):
    OUT.mkdir(exist_ok=True)
    log(f"Final URL: {page.url}")
    try:
        page.screenshot(path=OUT / "page.png", full_page=True, timeout=15000)
    except Error as error:
        log(f"Screenshot failed: {error}")
    text = []
    for i, frame in enumerate(page.frames):
        log(f"Frame {i}: {frame.url}")
        try:
            (OUT / f"frame-{i}.html").write_text(frame.content(), encoding="utf-8")
        except Error as error:
            log(f"Could not read HTML of frame {i}: {error}")
        body = frame_text(frame)
        print(f"--- visible text, frame {i} ---\n{body[:1500]}")
        text.append(f"--- frame {i}: {frame.url} ---\n{body}")
    (OUT / "text.txt").write_text("\n\n".join(text), encoding="utf-8")
    (OUT / "log.txt").write_text("\n".join(logs), encoding="utf-8")


def watch(page):
    def on_response(response):
        if response.request.is_navigation_request() or response.status >= 400:
            log(f"HTTP {response.status} {response.url.split('?')[0]}")

    page.on("response", on_response)
    page.on("console", lambda m: m.type == "error" and log(f"Console: {m.text}"))
    page.on("pageerror", lambda e: log(f"Page error: {e}"))
    page.on("requestfailed",
            lambda r: log(f"Request failed: {r.url.split('?')[0]} ({r.failure})"))
    page.on("websocket", lambda w: log(f"WebSocket: {w.url.split('?')[0]}"))


def run(page):
    page.goto(APP_URL, wait_until="domcontentloaded", timeout=90000)
    start = last_known = time.monotonic()
    clicked_at = previous = None

    while time.monotonic() - start < TOTAL_TIMEOUT:
        state, frame = inspect(page)
        now = time.monotonic()
        if state != previous:
            log(f"State: {state}")
            previous = state
        if state != "unknown":
            last_known = now

        if state == "awake":
            page.wait_for_timeout(DWELL * 1000)
            if inspect(page)[0] != "awake":
                continue
            log("SUCCESS: app rendered" + (" after wake-up." if clicked_at else "."))
            return
        if state == "error":
            raise RuntimeError("The app or Streamlit is showing an error.")
        # Click once; retry only if the button is still there 60 seconds later.
        if state == "asleep" and (clicked_at is None or now - clicked_at > 60):
            frame.get_by_role("button", name=WAKE).first.click(timeout=15000)
            clicked_at = now
            log("Clicked the wake-up button.")
        if state == "unknown" and now - last_known > UNKNOWN_TIMEOUT:
            raise RuntimeError(f"Unrecognised page for {UNKNOWN_TIMEOUT}s.")
        page.wait_for_timeout(3000)

    raise RuntimeError(f"App did not render within {TOTAL_TIMEOUT}s.")


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        watch(page)
        try:
            run(page)
        except Exception as error:
            log(f"FAILED: {error}")
            save_debug(page)
            sys.exit(1)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
