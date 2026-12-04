"""
tests/test_phase12_integration.py
==================================
Phase 12 & 13 integration tests:
  - Renders app.py headlessly using Streamlit AppTest
  - Verifies the Dashboard loads with zero exceptions
  - Navigates through every sidebar page and verifies zero exceptions

Run with:
    python -m pytest tests/test_phase12_integration.py -v
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


def test_streamlit_app_renders_all_pages_without_exception():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Dashboard raised exception: {at.exception}"

    # Verify sidebar radio options exist and navigate each page
    assert len(at.sidebar.radio) == 1
    options = at.sidebar.radio[0].options
    assert len(options) == 8

    for page_label in options:
        at.sidebar.radio[0].set_value(page_label).run()
        assert not at.exception, f"Page '{page_label}' raised exception: {at.exception}"

