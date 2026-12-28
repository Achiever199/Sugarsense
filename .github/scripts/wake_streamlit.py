
import re
from playwright.sync_api import sync_playwright, TimeoutError

APP_URL = "https://sugarrsseennssee.streamlit.app/"

def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        try:
            print("Opening Streamlit application...")

            page.goto(
                APP_URL,
                wait_until="domcontentloaded",
                timeout=90000
            )

            wake_button = page.get_by_role(
                "button",
                name=re.compile(
                    r"Yes, get this app back up",
                    re.IGNORECASE
                )
            )

            try:
                wake_button.wait_for(
                    state="visible",
                    timeout=12000
                )

                print("Sleeping app detected!")
                print("Clicking the wake-up button...")

                wake_button.click(timeout=15000)

                wake_button.wait_for(
                    state="hidden",
                    timeout=180000
                )

                print("Wake-up request completed!")

            except TimeoutError:
                print("No sleep button detected.")

            app = page.locator(
                '[data-testid="stAppViewContainer"]'
            )

            app.wait_for(
                state="visible",
                timeout=180000
            )

            print("Streamlit app is responding!")

        except Exception:
            page.screenshot(
                path="wake-failure.png",
                full_page=True
            )
            raise

        finally:
            browser.close()


if __name__ == "__main__":
    main()
