"""Safe file reading for the GUI (outside the frozen estimation code in soh/).

Added 2026-11-20 after the extended invalid-input test showed that an empty or binary upload
crashed the GUI before any input check could run. Unreadable files now become a Rejected result.
"""
from __future__ import annotations

import pandas as pd


def read_upload(src) -> tuple[pd.DataFrame | None, str]:
    """Return (DataFrame, "") or (None, reason) for a path or uploaded file object."""
    try:
        df = pd.read_csv(src)
    except pd.errors.EmptyDataError:
        return None, "File is empty"
    except UnicodeDecodeError:
        return None, "File is not a text CSV (binary content)"
    except (pd.errors.ParserError, ValueError) as e:
        return None, f"File could not be parsed as CSV ({type(e).__name__})"
    if df.empty:
        return None, "File has a header but no data rows"
    return df, ""
