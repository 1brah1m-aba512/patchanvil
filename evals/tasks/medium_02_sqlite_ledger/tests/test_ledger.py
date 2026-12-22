import sqlite3

import pytest
from src.ledger import create_account, get_balances, init_ledger, record_entry


def test_empty_ledger_returns_empty_list() -> None:
    conn = init_ledger()
    assert get_balances(conn) == []


def test_credit_only_account_balance() -> None:
    conn = init_ledger()
    acc = create_account(conn, "alice")
    record_entry(conn, acc, "credit", 500)
    record_entry(conn, acc, "credit", 250)
    assert get_balances(conn) == [("alice", 750)]


def test_invalid_entry_kind_rejected() -> None:
    conn = init_ledger()
    acc = create_account(conn, "alice")
    with pytest.raises(sqlite3.IntegrityError):
        record_entry(conn, acc, "refund", 100)


def test_account_without_entries_has_zero_balance() -> None:
    conn = init_ledger()
    create_account(conn, "empty")
    acc = create_account(conn, "active")
    record_entry(conn, acc, "credit", 300)
    assert get_balances(conn) == [("active", 300), ("empty", 0)]


def test_debits_subtract_from_credits_and_sorted_by_name() -> None:
    conn = init_ledger()
    zoe = create_account(conn, "zoe")
    adam = create_account(conn, "adam")
    record_entry(conn, zoe, "credit", 1000)
    record_entry(conn, zoe, "debit", 350)
    record_entry(conn, adam, "debit", 200)
    assert get_balances(conn) == [("adam", -200), ("zoe", 650)]
