import sys

from playwright.sync_api import sync_playwright

out = sys.argv[1] if len(sys.argv) > 1 else "debug_shot.png"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1000, "height": 900})
    page.goto("http://127.0.0.1:5055/")
    page.wait_for_timeout(1500)
    page.screenshot(path=out, full_page=True)
    browser.close()

print(f"saved {out}")
