import pytest

from core.tools.arg_validation import (
    find_invalid_subject,
    looks_like_subject,
    normalize_fio,
)


@pytest.mark.parametrize(
    "value",
    [
        "Иванов И.",
        "Иванов И.И.",
        "Иванов И. В.",
        "Иванова А.С.",
        "иванов и.и.",
        "Ёлкин-Петров ё.",
        "О К.",
    ],
)
def test_subject_accepts_surname_with_initials(value):
    assert looks_like_subject(value)


@pytest.mark.parametrize(
    "value",
    ["И.", "И.И.", "И. И.", "Иванов И.В.А.", "Иванов И.В", "Иванов И..", "да"],
)
def test_subject_rejects_missing_surname_or_malformed_initials(value):
    assert not looks_like_subject(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("иванов и.и.", "Иванов И.И."),
        ("  иванов   и.  в.  ", "Иванов И. В."),
        ("иванова а.", "Иванова А."),
        ("иванов иван", "Иванов Иван"),
        ("i.ivanov", "i.ivanov"),
        ("i.ivanov@example.com", "i.ivanov@example.com"),
        ("И.", "И."),
    ],
)
def test_normalize_fio(value, expected):
    assert normalize_fio(value) == expected


def test_mailbox_tool_subject_accepts_name_with_initials():
    tool_call = {
        "name": "get_exchange_mailbox_info",
        "args": {"user_identifier": "Иванов И.И."},
    }
    assert find_invalid_subject([tool_call]) is None
