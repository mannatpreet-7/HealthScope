"""Headless smoke test that visits every page and reports exceptions.

Uses Streamlit's official :class:`AppTest` harness, so it exercises the real
script including model training, the prediction form and the upload page.

Usage::

    python scripts/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.config import PAGES  # noqa: E402


def main() -> int:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)

    failures: list[tuple[str, str]] = []

    app.run()
    if app.exception:
        failures.append(("Overview", str(app.exception[0].value)))

    for page in PAGES[1:]:
        app.sidebar.radio[0].set_value(page).run()
        if app.exception:
            failures.append((page, str(app.exception[0].value)))

    # Exercise the prediction form: fill and submit, then re-render.
    app.sidebar.radio[0].set_value("Prediction").run()
    if app.form_submit_button:
        app.form_submit_button[0].click().run()
        if app.exception:
            failures.append(("Prediction (submitted)", str(app.exception[0].value)))

    if failures:
        print("FAILED")
        for page, error in failures:
            print(f"  - {page}: {error}")
        return 1

    print(f"OK - {len(PAGES)} pages rendered without exceptions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
