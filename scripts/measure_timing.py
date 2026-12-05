"""R5/R7 evidence: time checks + features + model + decision for every NASA session, and peak memory.
This measures the processing pipeline only (not browser rendering). Prints machine info.
Usage: python scripts/measure_timing.py > results/timing_<machine>.txt
"""
import platform, resource, sys, time, warnings
from pathlib import Path
import joblib, numpy as np
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.nasa_loader import load_folder  # noqa: E402
from soh.pipeline import run  # noqa: E402

bundle = joblib.load(ROOT / "models/demo_bundle.joblib")
S, _ = load_folder(ROOT / "raw")
ms = []
for s in S:
    t0 = time.perf_counter(); run(s, "nasa_18650_24C", bundle); ms.append(1000 * (time.perf_counter() - t0))
ms = np.array(ms)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mb = rss / 1024 if sys.platform != "darwin" else rss / 1024 / 1024
print(f"machine: {platform.platform()} | {platform.processor() or platform.machine()} | python {platform.python_version()}")
print(f"sessions: {len(ms)} | median {np.median(ms):.1f} ms | p95 {np.percentile(ms, 95):.1f} ms | max {ms.max():.1f} ms")
print(f"peak process memory (loader + all sessions): {rss_mb:.0f} MB")
