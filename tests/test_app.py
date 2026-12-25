"""Runs every page headlessly and uses its controls."""

import pytest
from streamlit.testing.v1 import AppTest

from supportiq import config
from supportiq.data.live import LiveFeedError

PAGES = ["overview", "analytics", "analyse", "live", "upload", "explorer", "performance", "about"]


def open_page(name: str) -> AppTest:
    return AppTest.from_file(str(config.ROOT / "app_pages" / f"{name}.py"), default_timeout=60).run()


def table(app: AppTest):
    return app.dataframe[0].value


@pytest.mark.parametrize("name", PAGES)
def test_page_opens_without_errors(name):
    app = open_page(name)
    assert not app.exception
    assert not app.error
    assert app.title


def test_entry_point_runs():
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception


def test_overview_airline_filter_changes_the_numbers():
    app = open_page("overview")
    before = app.subheader[0].value
    app.selectbox[0].select("JetBlue").run()
    assert not app.exception
    assert app.subheader[0].value != before


def submit(message: str) -> AppTest:
    app = open_page("analyse")
    app.text_area[0].set_value(message)
    return app.button[0].click().run()


def test_analyse_accepts_a_message():
    app = submit("My bag is lost and nobody answers the phone")
    assert not app.exception
    assert any("Priority points" in item.value for item in app.subheader)


@pytest.mark.parametrize("message", ["", "   ", "???", "9999"])
def test_analyse_explains_invalid_input(message):
    app = submit(message)
    assert not app.exception
    assert len(app.warning) == 1


def test_analyse_escapes_markup():
    app = submit("<script>alert(1)</script> my bag is lost")
    assert not app.exception
    assert not any("<script>" in str(item.proto) for item in app.get("html"))


def test_explorer_filters_apply_together():
    app = open_page("explorer")
    everything = len(table(app))
    app.multiselect(key="f_category").set_value(["Baggage"])
    app.multiselect(key="f_priority").set_value(["High"]).run()
    rows = table(app)
    assert 0 < len(rows) < everything
    assert set(rows["category"]) == {"Baggage"} and set(rows["priority"]) == {"High"}


def test_explorer_search_and_empty_state():
    app = open_page("explorer")
    app.text_input(key="q").set_value("wheelchair").run()
    assert table(app)["message"].str.contains("wheelchair", case=False).all()
    app.text_input(key="q").set_value("(no such [text").run()
    assert not app.exception
    assert "No tickets match" in app.info[0].value


@pytest.mark.parametrize("step", ["Day", "6 hours", "Hour"])
@pytest.mark.parametrize("measure", ["Share of all tickets", "Number of complaints"])
def test_analytics_controls(step, measure):
    app = open_page("analytics")
    app.selectbox[1].select("Baggage")
    app.selectbox[2].select(step)
    app.selectbox[3].select(measure).run()
    assert not app.exception


def upload(content: bytes, name: str = "mine.csv") -> AppTest:
    app = open_page("upload")
    app.file_uploader[0].set_value((name, content, "text/csv")).run()
    return app


def analysed(content: bytes) -> AppTest:
    app = upload(content)
    return next(b for b in app.button if b.label.startswith("Analyse")).click().run()


def page_with_upload(name: str, source: AppTest) -> AppTest:
    page = AppTest.from_file(str(config.ROOT / "app_pages" / f"{name}.py"), default_timeout=60)
    page.session_state["upload"] = source.session_state["upload"]
    page.session_state["source"] = "Your upload"
    return page.run()


SAMPLE = config.SAMPLE_UPLOAD_PATH.read_bytes()
UPLOADS = {
    "sample": SAMPLE,
    "no dates": b"message\nMy bag is lost\nGreat crew, thanks\n",
    "one ticket": b"message,date\nMy bag is lost and nobody helps,2026-01-05\n",
    "praise only": b"message\nThank you, amazing crew!\n",
    "long period": b"date,message\n2024-01-05,Lost my bag again\n2026-02-07,Flight cancelled and no help\n",
}


@pytest.mark.parametrize("kind", UPLOADS)
@pytest.mark.parametrize("name", ["overview", "analytics", "explorer"])
def test_reports_work_with_uploads(kind, name):
    source = analysed(UPLOADS[kind])
    assert not source.exception and not source.error
    page = page_with_upload(name, source)
    assert not page.exception
    if name == "explorer":
        assert len(table(page)) == len(source.session_state["upload"]["tickets"])


def test_upload_does_not_change_the_original_data():
    analysed(SAMPLE)
    assert "14,427" in open_page("overview").subheader[0].value


def test_upload_explains_a_bad_file():
    app = upload(b"message\n")
    assert not app.exception
    assert "no tickets" in app.error[0].value


def test_uploaded_messages_cannot_inject_markup():
    page = page_with_upload("overview", analysed(b"message\n<script>alert(1)</script> my bag is lost\n"))
    assert not any("<script>" in str(item.proto) for item in page.get("html"))


def test_data_switch_works_in_both_directions():
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60)
    app.session_state["upload"] = analysed(SAMPLE).session_state["upload"]
    app.session_state["source"] = "Your upload"
    app.run()
    for choice, total in [
        ("Original dataset", "14,427"),
        ("Your upload", "12 "),
        ("Original dataset", "14,427"),
    ]:
        app.sidebar.radio[0].set_value(choice).run()
        assert not app.exception
        assert app.main.subheader[0].value.startswith(total)


@pytest.mark.parametrize("name", ["overview", "analytics", "explorer"])
def test_reports_work_with_live_tickets(name):
    page = AppTest.from_file(str(config.ROOT / "app_pages" / f"{name}.py"), default_timeout=60)
    page.session_state["source"] = "Live tickets"
    page.run()
    assert not page.exception and not page.error
    assert "live tickets" in page.info[0].value


def test_live_page_explains_an_empty_sheet(feed):
    feed["content"] = b"date,message\n"
    app = open_page("live")
    assert not app.exception
    assert "No tickets have been approved" in app.info[0].value


def test_live_outage_does_not_break_the_app(feed):
    feed["content"] = LiveFeedError("The live ticket sheet did not answer.")
    app = open_page("live")
    assert not app.exception
    assert "did not answer" in app.error[0].value
    assert "14,427" in open_page("overview").subheader[0].value


def test_refresh_reads_the_sheet_again(feed):
    app = open_page("live")
    assert app.subheader[0].value.startswith("2 tickets")
    feed["content"] = b"date,message\n2026-12-25 06:47:38,My bag is lost\n"
    next(b for b in app.button if b.label == "Refresh").click().run()
    assert app.subheader[0].value.startswith("1 ticket,")
