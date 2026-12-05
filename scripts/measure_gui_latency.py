"""R5/R7 on the target laptop: end-to-end GUI response time, peak memory, and machine specs.

Starts the Streamlit app, drives it in a headless Chromium browser, and for each run selects a
charging record and times until the result for that record is shown on screen (status line with
the record name). Alternates records so every run is a fresh estimate. Samples the memory of the
app process (and children) throughout. Writes results/laptop_measurement.txt.

One-time setup (on the laptop):   pip install playwright psutil && python -m playwright install chromium
Run:                              python scripts/measure_gui_latency.py
"""
import os, platform, subprocess, sys, threading, time
from pathlib import Path

import psutil
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PORT = 8611
RUNS_PER_PROFILE = 10
CHROME = os.environ.get("CHROME_PATH")  # optional; default = Playwright's Chromium
PROFILES = {"NASA 18650": sorted(p.name for p in (ROOT / "data/examples").glob("*.csv")),
            "Oxford Kokam": sorted(p.name for p in (ROOT / "data/examples_oxford").glob("*.csv"))}


def specs():
    out = [f"OS: {platform.platform()}", f"Python: {platform.python_version()}",
           f"Logical CPUs: {psutil.cpu_count()}", f"RAM: {psutil.virtual_memory().total / 2**30:.1f} GB"]
    if sys.platform == "darwin":
        for key in ("machdep.cpu.brand_string", "hw.model"):
            try:
                out.append(f"{key}: " + subprocess.check_output(["sysctl", "-n", key], text=True).strip())
            except Exception:  # noqa: BLE001
                pass
    return out


def main():
    app = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                            "--server.port", str(PORT)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc = psutil.Process(app.pid)
    peak = [0.0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                rss = proc.memory_info().rss + sum(c.memory_info().rss for c in proc.children(recursive=True))
                peak[0] = max(peak[0], rss / 2**20)
            except psutil.Error:
                pass
            time.sleep(0.05)

    threading.Thread(target=sample, daemon=True).start()
    times = {}
    try:
        time.sleep(6)
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path=CHROME) if CHROME else p.chromium.launch()
            pg = b.new_page(viewport={"width": 1500, "height": 980})
            pg.goto(f"http://localhost:{PORT}", wait_until="networkidle")
            pg.wait_for_selector("text=Record", timeout=60000)
            boxes = pg.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]')
            for prof, files in PROFILES.items():
                boxes.nth(0).click(); pg.get_by_role("option", name=prof).first.click(); time.sleep(2)
                times[prof] = []
                for k in range(RUNS_PER_PROFILE + 1):
                    name = files[k % len(files)]
                    boxes.nth(1).click(); pg.keyboard.type(name[:15])
                    opt = pg.get_by_role("option", name=name)
                    t0 = time.perf_counter()
                    opt.click()
                    pg.locator("em", has_text=name).first.wait_for(timeout=60000)
                    pg.wait_for_selector("text=State of health", timeout=60000)
                    dt = time.perf_counter() - t0
                    if k:  # first run per profile = warm-up (model load), reported separately
                        times[prof].append(dt)
                    else:
                        times[prof + " (first, incl. model load)"] = [dt]
            b.close()
    finally:
        stop.set(); app.terminate()
    lines = ["== Laptop measurement (R5: GUI response time, R7: memory) =="] + specs()
    for prof, ts in times.items():
        ts = sorted(ts)
        lines.append(f"{prof}: n={len(ts)} | median {ts[len(ts)//2]:.2f} s | max {ts[-1]:.2f} s")
    lines.append(f"Peak memory of the app process (incl. children): {peak[0]:.0f} MB")
    lines.append("R5 target: <= 3 s per result. R7 target: < 2 GB, laptop CPU, no GPU/cloud.")
    text = "\n".join(lines)
    print(text)
    (ROOT / "results/laptop_measurement.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
