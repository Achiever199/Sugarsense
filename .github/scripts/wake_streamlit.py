
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

APP_URL = "https://sugarrsseennssee.streamlit.app/"

WAKE_PATTERN = re.compile(
    r"yes\s*,?\s*get this app back up",
    re.IGNORECASE
)


def get_body_text(page):
    try:
        return page.locator("body").inner_text(timeout=10000)
    except Exception:
        return ""


def app_is_visible(page):
    selectors = [
        '[data-testid="stAppViewContainer"]',
        '[data-testid="stMain"]',
        'div.stApp'
    ]

    for selector in selectors:
        try:
            element = page.locator(selector).first

            if element.count() > 0 and element.is_visible():
                return True

        except Exception:
            pass

    return False


def save_debug(page, response_status=None):
    body = get_body_text(page)

    print("\n========== DEBUG INFORMATION ==========")
    print("Current URL:", page.url)
    print("Page title:", page.title())
    print("HTTP status:", response_status)
    print("Page text:\n", body[:5000])

    try:
        print(
            "Available buttons:",
            page.get_by_role("button").all_inner_texts()
        )
    except Exception as error:
        print("Could not read buttons:", error)

    Path("wake-debug.txt").write_text(
        "URL: " + page.url +
        "\nTitle: " + page.title() +
        "\nHTTP status: " + str(response_status) +
        "\n\nPage text:\n" + body,
        encoding="utf-8"
    )

    try:
        page.screenshot(
            path="wake-debug.png",
            full_page=True
        )
        Path("wake-debug.html").write_text(
            page.content(),
            encoding="utf-8"
        )
        print("Debug screenshot and HTML saved.")

    except Exception as error:
        print("Could not save page:", error)


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        response_status = None
        wake_clicked = False

        try:
            print("Opening SugarSense app...")

            response = page.goto(
                APP_URL,
                wait_until="domcontentloaded",
                timeout=120000
            )

            if response:
                response_status = response.status

            print("HTTP status:", response_status)
            print("Final URL:", page.url)

            # Allow the page to render.
            page.wait_for_timeout(5000)

            for attempt in range(36):
                print(f"\nChecking page: {attempt + 1}/36")

                body = get_body_text(page)

                # Find and click the sleeping-page button.
                if not wake_clicked and WAKE_PATTERN.search(body):
                    print("Sleeping page detected!")

                    button = page.get_by_role(
                        "button",
                        name=WAKE_PATTERN
                    )

                    if button.count() > 0:
                        button.first.click(timeout=15000)
                    else:
                        text_element = page.get_by_text(
                            WAKE_PATTERN
                        )
                        text_element.first.click(timeout=15000)

                    print("Wake-up button clicked!")
                    wake_clicked = True

                    page.wait_for_timeout(5000)
                    continue

                # Check whether the actual app has loaded.
                if app_is_visible(page):
                    print("SugarSense app is visible!")
                    print("Wake-up check successful.")
                    return

                # Report what Streamlit is showing.
                if re.search(
                    r"waking up|in the oven",
                    body,
                    re.IGNORECASE
                ):
                    print("Streamlit is starting up...")

                elif re.search(
                    r"error running your app|resource limits",
                    body,
                    re.IGNORECASE
                ):
                    print("Streamlit is displaying an app error.")
                    break

                else:
                    print("App container not found yet.")
                    print("Page preview:", body[:500])

                page.wait_for_timeout(5000)

            save_debug(page, response_status)

            raise RuntimeError(
                "Could not confirm that SugarSense loaded. "
                "Check the saved debug files."
            )

        except Exception:
            save_debug(page, response_status)
            raise

        finally:
            browser.close()


if __name__ == "__main__":
    main()
