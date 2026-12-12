"""Headless smoke test that visits every page and reports exceptions.

Uses Streamlit's official :class:`AppTest` harness, so it exercises the real
script including model training and the prediction form.

Usage::

    python scripts/smoke_test.py
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["Overview", "Data explorer", "Model performance", "Prediction", "About"]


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

    # Exercise the prediction form: submit, then re-render.
    app.sidebar.radio[0].set_value("Prediction").run()
    if app.button:
        app.button[0].click().run()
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
