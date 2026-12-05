"""Extract the NASA Battery Data Set zip into raw/ (development cells) and raw_other/ (all other cells).

The NASA download ("5. Battery Data Set.zip") contains inner zips with B00xx.mat files.
Usage: python scripts/extract_nasa_zip.py "<path to 5.+Battery+Data+Set.zip>"
"""
import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV_CELLS = {"B0005.mat", "B0006.mat", "B0007.mat", "B0018.mat"}


def main(zip_path):
    (ROOT / "raw").mkdir(exist_ok=True)
    (ROOT / "raw_other").mkdir(exist_ok=True)
    outer = zipfile.ZipFile(zip_path)
    n = 0
    for name in outer.namelist():
        if not name.lower().endswith(".zip"):
            continue
        inner = zipfile.ZipFile(io.BytesIO(outer.read(name)))
        for item in inner.infolist():
            fname = Path(item.filename).name
            if not fname.endswith(".mat"):
                continue
            dest = ROOT / ("raw" if fname in DEV_CELLS else "raw_other") / fname
            if not dest.exists():
                dest.write_bytes(inner.read(item))
                n += 1
    print(f"extracted {n} .mat files into raw/ and raw_other/")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
