"""Accounts, sessions, expedite requests and the audit log, in one SQLite file.

The rules that matter are enforced by the database as well as the code: one active request per order,
nobody decides their own request, and audit rows cannot be changed or deleted."""
from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import Argon2Error, InvalidHashError

REASONS = {"complaint": "Customer complaint", "key_account": "Key account", "promise": "Promised date at risk",
           "other": "Other"}
ROLES = {"analyst": "Analyst", "lead": "Shift lead"}
IDLE, LONGEST = timedelta(minutes=30), timedelta(hours=12)      # one shift
MAX_FAILURES, FAILURE_WINDOW = 5, timedelta(minutes=15)

SCHEMA = """
create table if not exists users (username text primary key collate nocase, pw_hash text not null,
    role text not null check (role in ('analyst', 'lead')), disabled integer not null default 0, created_at text not null);
create table if not exists sessions (token_hash text primary key, username text not null collate nocase,
    csrf text not null, created_at text not null, seen_at text not null);
create table if not exists login_failures (username text not null collate nocase, at text not null);
create table if not exists requests (id integer primary key, order_id text not null,
    requested_by text not null collate nocase, reason text not null, note text not null, requested_at text not null,
    status text not null default 'pending' check (status in ('pending', 'approved', 'rejected')),
    decided_by text collate nocase, decided_at text, decision_note text not null default '',
    check (decided_by is null or decided_by <> requested_by),
    check ((status = 'pending') = (decided_by is null)));
create unique index if not exists one_active_request on requests (order_id) where status in ('pending', 'approved');
create table if not exists audit (id integer primary key, at text not null, username text not null,
    event text not null, detail text not null);
create trigger if not exists audit_no_update before update on audit begin select raise(abort, 'audit is append-only'); end;
create trigger if not exists audit_no_delete before delete on audit begin select raise(abort, 'audit is append-only'); end;
create table if not exists feedback (id integer primary key, at text not null, username text not null,
    message text not null, understood_as text not null);
"""


class StoreError(ValueError):
    """A refusal with a message fit to show the user."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.hasher = PasswordHasher()                          # Argon2id
        self.dummy = self.hasher.hash(secrets.token_hex(16))
        with self._db() as db:
            db.execute("pragma journal_mode = wal")
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self, write: bool = False):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            if write:
                db.execute("begin immediate")                   # one writer at a time: check, then change
            yield db
            if write:
                db.execute("commit")
        except BaseException:
            if db.in_transaction:
                db.execute("rollback")
            raise
        finally:
            db.close()

    @staticmethod
    def _log(db, username: str, event: str, detail: str = "") -> None:
        db.execute("insert into audit (at, username, event, detail) values (?,?,?,?)",
                   (_now().isoformat(), username, event, detail))

    # accounts
    def _hash(self, password: str) -> str:
        if len(password) < 12:
            raise StoreError("the password needs at least 12 characters")
        return self.hasher.hash(password)

    def add_user(self, username: str, password: str, role: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9._-]{2,40}", username):
            raise StoreError("user names use 2-40 letters, digits, dots, dashes or underscores")
        if role not in ROLES:
            raise StoreError("unknown role")
        pw = self._hash(password)
        with self._db(write=True) as db:
            if db.execute("select 1 from users where username = ?", (username,)).fetchone():
                raise StoreError("that user name is taken")
            db.execute("insert into users (username, pw_hash, role, created_at) values (?,?,?,?)",
                       (username, pw, role, _now().isoformat()))
            self._log(db, username, "account created", role)

    def _change_user(self, username: str, sql: str, args: tuple, event: str) -> None:
        with self._db(write=True) as db:
            if not db.execute(f"update users set {sql} where username = ?", (*args, username)).rowcount:
                raise StoreError("no such user")
            db.execute("delete from sessions where username = ?", (username,))      # log out everywhere
            self._log(db, username, event)

    def set_password(self, username: str, password: str) -> None:
        self._change_user(username, "pw_hash = ?", (self._hash(password),), "password changed")

    def disable_user(self, username: str) -> None:
        self._change_user(username, "disabled = 1", (), "account disabled")

    def users(self) -> list[dict]:
        with self._db() as db:
            return [dict(r) for r in db.execute("select username, role, disabled from users order by username")]

    # sessions
    def login(self, username: str, password: str) -> str:
        """A new session token. The same message for every failure, so user names cannot be probed."""
        since = (_now() - FAILURE_WINDOW).isoformat()
        with self._db() as db:
            fails = db.execute("select count(*) from login_failures where username = ? and at > ?",
                               (username, since)).fetchone()[0]
            u = db.execute("select * from users where username = ? and not disabled", (username,)).fetchone()
        if fails >= MAX_FAILURES:
            raise StoreError("Too many failed attempts. Wait 15 minutes and try again.")
        try:
            ok = self.hasher.verify(u["pw_hash"] if u else self.dummy, password) and u is not None
        except (Argon2Error, InvalidHashError):
            ok = False
        with self._db(write=True) as db:
            if not ok:
                db.execute("delete from login_failures where at <= ?", (since,))
                db.execute("insert into login_failures values (?,?)", (username[:40], _now().isoformat()))
                # people sometimes type a password in the name box, so unknown names are not kept in the log
                self._log(db, u["username"] if u else "(unknown)", "login failed")
            else:
                db.execute("delete from login_failures where username = ?", (username,))
                token = self._new_session(db, u["username"])
        if not ok:
            raise StoreError("Wrong user name or password.")
        return token

    def _new_session(self, db, username: str) -> str:
        token, now = secrets.token_urlsafe(32), _now().isoformat()
        db.execute("delete from sessions where created_at < ?", ((_now() - LONGEST).isoformat(),))
        db.execute("insert into sessions values (?,?,?,?,?)", (_sha(token), username, secrets.token_urlsafe(32), now, now))
        self._log(db, username, "login")
        return token

    def open_session(self, username: str) -> str:
        """Sign in without a password. Only the public demo does this."""
        with self._db(write=True) as db:
            return self._new_session(db, username)

    def session(self, token: str | None) -> dict | None:
        """{username, role, csrf} for a live session. The role is read fresh on every request."""
        if not token:
            return None
        now = _now()
        with self._db() as db:
            r = db.execute("""select s.*, u.role, u.username as name from sessions s join users u using (username)
                              where token_hash = ? and not u.disabled""", (_sha(token),)).fetchone()
            if not r or now - datetime.fromisoformat(r["seen_at"]) > IDLE \
                    or now - datetime.fromisoformat(r["created_at"]) > LONGEST:
                return None
            if now - datetime.fromisoformat(r["seen_at"]) > timedelta(minutes=1):
                db.execute("update sessions set seen_at = ? where token_hash = ?", (now.isoformat(), _sha(token)))
        return {"username": r["name"], "role": r["role"], "csrf": r["csrf"]}

    def logout(self, token: str) -> None:
        with self._db(write=True) as db:
            db.execute("delete from sessions where token_hash = ?", (_sha(token),))

    # requests
    def request_expedite(self, order_id: str, username: str, reason: str, note: str = "") -> int:
        if reason not in REASONS:
            raise StoreError("Choose a reason from the list.")
        note = note.strip()[:500]
        if reason == "other" and not note:
            raise StoreError("Please describe the reason in the note.")
        with self._db(write=True) as db:
            old = db.execute("select * from requests where order_id = ? and status <> 'rejected'", (order_id,)).fetchone()
            if old:
                raise StoreError("This order already has a request waiting for approval." if old["status"] == "pending"
                                 else "This order has already been approved for expediting.")
            rid = db.execute("insert into requests (order_id, requested_by, reason, note, requested_at) values (?,?,?,?,?)",
                             (order_id, username, reason, note, _now().isoformat())).lastrowid
            self._log(db, username, "expedite requested", f"request {rid}, order {order_id}, {reason}")
        return rid

    def decide(self, request_id: int, username: str, approve: bool, note: str = "") -> dict:
        note = note.strip()[:500]
        if not approve and not note:
            raise StoreError("Please say why you are rejecting it, so the analyst knows.")
        with self._db(write=True) as db:
            u = db.execute("select role from users where username = ? and not disabled", (username,)).fetchone()
            if not u or u["role"] != "lead":
                raise StoreError("Only a shift lead can decide requests.")
            r = db.execute("select * from requests where id = ?", (request_id,)).fetchone()
            if not r:
                raise StoreError("No such request.")
            if r["status"] != "pending":
                raise StoreError(f"This request was already {r['status']} by {r['decided_by']}.")
            if r["requested_by"].lower() == username.lower():
                raise StoreError("You made this request, so another shift lead has to decide it.")
            status = "approved" if approve else "rejected"
            db.execute("update requests set status = ?, decided_by = ?, decided_at = ?, decision_note = ? where id = ?",
                       (status, username, _now().isoformat(), note, request_id))
            self._log(db, username, f"expedite {status}", f"request {request_id}, order {r['order_id']}")
        return {**dict(r), "status": status}

    def get_request(self, request_id: int) -> dict | None:
        with self._db() as db:
            r = db.execute("select * from requests where id = ?", (request_id,)).fetchone()
        return dict(r) if r else None

    def requests(self, order_id: str | None = None, pending: bool | None = None, limit: int = 100) -> list[dict]:
        where, args = ["1"], []
        if order_id:
            where, args = [*where, "order_id = ?"], [order_id]
        if pending is not None:
            where.append("status = 'pending'" if pending else "status <> 'pending'")
        order = "requested_at" if pending else "coalesce(decided_at, requested_at) desc"
        with self._db() as db:
            return [dict(r) for r in db.execute(
                f"select * from requests where {' and '.join(where)} order by {order} limit ?", (*args, limit))]

    def active_orders(self) -> dict[str, str]:
        with self._db() as db:
            return dict(db.execute("select order_id, status from requests where status <> 'rejected'").fetchall())

    def add_feedback(self, username: str, message: str, understood_as: str) -> None:
        with self._db(write=True) as db:
            db.execute("insert into feedback (at, username, message, understood_as) values (?,?,?,?)",
                       (_now().isoformat(), username, message[:500], understood_as[:200]))
