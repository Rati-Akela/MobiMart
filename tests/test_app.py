"""Headless UI tests with Streamlit's AppTest: every page renders without an exception."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PAGES = {
    "overview": "overview.render()",
    "forecast": "forecast.render()",
    "inventory": "inventory_page.render(0.2)",
    "transfers": "transfers_page.render(0.2)",
    "eol": "eol_page.render(0.2)",
}


ROOT = Path(__file__).resolve().parent.parent


def run_page(call: str, timeout: int = 120) -> AppTest:
    script = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        "from dashboard import overview, forecast, inventory_page, transfers_page, eol_page\n"
        f"{call}\n"
    )
    return AppTest.from_string(script, default_timeout=timeout).run()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = run_page(PAGES[page])
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.title) == 1


def test_full_app_boots_and_slider_exists():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert at.sidebar.slider[0].value == 20
    assert len(at.metric) == 4


@pytest.mark.parametrize("pct", [0.0, 0.5])
def test_extreme_safety_levels_do_not_break_pages(pct):
    for call in ("inventory_page.render({})", "transfers_page.render({})", "eol_page.render({})"):
        at = run_page(call.format(pct))
        assert not at.exception, (call, pct, [e.value for e in at.exception])


def test_inventory_kpis_react_to_segment_filter():
    at = run_page("inventory_page.render(0.2)")
    before = at.metric[0].value
    at.multiselect[0].set_value(["Flagship"]).run()
    assert not at.exception
    assert at.metric[0].value != before
