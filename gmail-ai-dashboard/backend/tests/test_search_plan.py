from datetime import datetime, timezone

from app.rag.query_constraints import received_date_bounds
from app.rag.search_plan import date_only_request, gmail_search_query, requested_sender, sender_only_request


def test_sender_name_and_angle_bracket_address_are_normalized():
    query = "Give mails that we received from Aadi Jadhav <adijadhav651@gmail.com>"

    assert requested_sender(query) == "adijadhav651@gmail.com"
    assert sender_only_request(query) is True
    gmail_query = gmail_search_query(query)
    assert 'from:"adijadhav651@gmail.com"' in gmail_query
    assert "category:primary" not in gmail_query
    assert "category:social" not in gmail_query
    assert "-in:spam" in gmail_query
    assert "-in:trash" in gmail_query
    assert "-in:drafts" in gmail_query


def test_date_scoped_summaries_use_the_exhaustive_local_path():
    assert date_only_request("Summarize this week's mails") is True
    assert date_only_request("Summarize this week’s mails") is True


def test_plain_sender_requests_are_deterministic_even_with_filler_words():
    assert sender_only_request("A few mails that we received from chess.com") is True


def test_live_query_preserves_explicit_gmail_state_filters():
    query = gmail_search_query("Show the latest unread inbox emails")
    assert "is:unread" in query
    assert "in:inbox" in query


def test_common_topic_typo_preserves_original_and_adds_canonical_spelling():
    query = gmail_search_query("Search emails regarding mony")
    assert "{mony money}" in query


def test_bare_from_calendar_day_means_that_day_and_is_not_a_sender():
    query = "Summarize unread emails from 20 aug"
    now = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
    start, end = received_date_bounds(query, now)

    assert start == datetime(2026, 8, 19, 18, 30, tzinfo=timezone.utc)
    assert end == datetime(2026, 8, 20, 18, 30, tzinfo=timezone.utc)
    assert requested_sender(query) is None
    gmail_query = gmail_search_query(query)
    assert "is:unread" in gmail_query
    assert "from:\"20 aug\"" not in gmail_query
    assert "after:" in gmail_query and "before:" in gmail_query


def test_since_date_remains_open_ended_and_explicit_date_range_is_preserved():
    now = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
    since_start, since_end = received_date_bounds("emails since 20 Aug", now)
    range_start, range_end = received_date_bounds("emails from 20 Aug to 21 Aug", now)

    assert since_start == datetime(2026, 8, 19, 18, 30, tzinfo=timezone.utc)
    assert since_end == now
    assert range_start == since_start
    assert range_end == datetime(2026, 8, 21, 18, 30, tzinfo=timezone.utc)
    assert requested_sender("emails from 20 Aug to 21 Aug") is None
