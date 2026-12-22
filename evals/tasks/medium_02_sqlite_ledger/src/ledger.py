"""In-memory SQLite account ledger."""

from __future__ import annotations

import sqlite3


def init_ledger() -> sqlite3.Connection:
    """Create and initialize an in-memory SQLite ledger database."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE accounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL
        );
        CREATE TABLE entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id INTEGER NOT NULL REFERENCES accounts(id),
            kind TEXT NOT NULL CHECK(kind IN ('credit', 'debit')),
            amount_cents INTEGER NOT NULL CHECK(amount_cents >= 0)
        );
        """
    )
    return conn


def create_account(conn: sqlite3.Connection, name: str) -> int:
    """Insert an account and return its integer ID."""
    cur = conn.execute("INSERT INTO accounts (name) VALUES (?)", (name,))
    assert cur.lastrowid is not None
    return int(cur.lastrowid)


def record_entry(conn: sqlite3.Connection, account_id: int, kind: str, amount_cents: int) -> None:
    """Record a credit or debit entry for an account."""
    conn.execute(
        "INSERT INTO entries (account_id, kind, amount_cents) VALUES (?, ?, ?)",
        (account_id, kind, amount_cents),
    )


def get_balances(conn: sqlite3.Connection) -> list[tuple[str, int]]:
    """Return (account_name, net_balance_cents) sorted ascending by account name."""
    rows = conn.execute(
        """
        SELECT a.name,
               SUM(CASE WHEN e.kind = 'credit' THEN e.amount_cents ELSE e.amount_cents END)
        FROM accounts a
        INNER JOIN entries e ON e.account_id = a.id
        GROUP BY a.id, a.name
        ORDER BY a.id ASC
        """
    ).fetchall()
    return [(str(name), int(balance)) for name, balance in rows]
