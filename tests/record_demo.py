"""Record a short backup demo of the GUI (headless browser video).
Shows: NASA estimate on an unseen cell -> Oxford estimate -> broken file rejected.
Usage: streamlit run app.py --server.port 8599 &   then   python tests/record_demo.py <out_dir>
"""
import sys, time
from playwright.sync_api import sync_playwright

out = sys.argv[1]
CHROME = sys.argv[2] if len(sys.argv) > 2 else None
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"]) if CHROME else p.chromium.launch()
    ctx = b.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=out,
                        record_video_size={"width": 1440, "height": 900})
    pg = ctx.new_page()
    pg.goto("http://localhost:8599", wait_until="networkidle")
    pg.wait_for_selector("text=Record", timeout=60000)
    time.sleep(3)
    boxes = pg.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]')

    def pick(box, text, typed=None):
        boxes.nth(box).click(); time.sleep(0.8)
        if typed:
            pg.keyboard.type(typed, delay=60); time.sleep(0.6)
        pg.get_by_role("option", name=text).first.click(); time.sleep(1.2)

    def estimate(wait=6):
        pg.get_by_role("button", name="Estimate").click(); time.sleep(wait)

    # 1) NASA profile, unseen cell B0007
    pick(1, "B0007_c287_cap1.611Ah.csv", "B0007_c287"); estimate(7)
    pg.mouse.wheel(0, 500); time.sleep(4); pg.mouse.wheel(0, -500); time.sleep(1)
    # 2) Oxford profile, unseen cell OX8
    pick(0, "Oxford Kokam pouch, 0.74 Ah, CC 0.74 A to 4.2 V (no CV), ~40 °C")
    pick(1, "OX8_cyc4200_cap0.625Ah.csv", "OX8_cyc4200"); estimate(7)
    # 3) Back to NASA, broken file (charged at 1.0 A instead of 1.5 A)
    pick(0, "NASA 18650 Li-ion, 2.0 Ah, CC 1.5 A to 4.2 V, CV to 20 mA, ~24 °C")
    pick(1, "broken_13_wrong_current_1A.csv", "broken_13"); estimate(7)
    pg.mouse.wheel(0, 400); time.sleep(4)
    ctx.close(); b.close()
print("video saved in", out)
