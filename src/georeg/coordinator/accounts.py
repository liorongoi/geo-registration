"""georeg's own user accounts, for a server with no company directory (ADR 0022).

An administrator adds each person on the web app's Users screen. The accounts are in one
JSON file beside the local administrator's hash, readable by the service's account only:
each has a name, the name the screens show, whether they are an administrator, and a scrypt
hash of the password (:mod:`georeg.coordinator.auth`), never the password.

A user whose account is removed, or whose password or rights an administrator changes, is
signed out at once.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Annotated, Any, Final

from fastapi import FastAPI, HTTPException, Request, status
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from georeg.audit import AuditLog
from georeg.coordinator.auth import (
    COOKIE,
    LOCAL_ADMIN,
    MAX_INPUT,
    MIN_PASSWORD,
    LocalAdmin,
    Sessions,
    Throttle,
    User,
    check_password,
    password_hash,
    set_admin_password,
    write_private,
)
from georeg.coordinator.tokens import Tokens

#: An account's name: as an AD account's, in lower case.
NAME: Final = r"^[a-z0-9][a-z0-9._-]{0,63}$"
#: Names no user may have: the local administrator's, and the one that stands for a server
#: with no sign-in (api.ANYONE), whose jobs may be here still.
RESERVED: Final = frozenset({LOCAL_ADMIN, "local"})
#: The most accounts kept: the file is read and written whole.
MAX_ACCOUNTS: Final = 500


@dataclass(frozen=True, slots=True)
class Account:
    display: str
    admin: bool
    password: str  # the scrypt hash


class AccountError(ValueError):
    """A change that cannot be made: why, in words for the administrator."""


class RemovedError(AccountError):
    """A name whose user was removed: whoever has it gets that user's jobs."""


class LocalAccounts:
    """The accounts in the file ``path`` (none while it is missing); a
    :class:`~georeg.coordinator.auth.Directory`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        # Checked for a name that is not there, so that the answer takes as long.
        self._nobody = password_hash("no account has this password")

    def _read(self) -> tuple[dict[str, Account], set[str]]:
        """The accounts, and the names of users who were removed."""
        try:
            raw: Any = json.loads(self.path.read_text(encoding="utf-8"))
            return {name: Account(**a) for name, a in raw["users"].items()}, set(raw["removed"])
        except FileNotFoundError:
            return {}, set()
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise AccountError(f"{self.path.name} cannot be read: {exc}") from None

    def _write(self, accounts: dict[str, Account], removed: set[str]) -> None:
        users = {name: asdict(a) for name, a in sorted(accounts.items())}
        kept = {"users": users, "removed": sorted(removed - set(users))}
        write_private(self.path, json.dumps(kept, indent=1) + "\n")

    def authenticate(self, name: str, password: str) -> User | None:
        name = name.lower()
        found = self._read()[0].get(name)
        good = check_password(password, self._nobody if found is None else found.password)
        return User(name, found.display, admin=found.admin) if found and good else None

    def all(self) -> dict[str, Account]:
        return self._read()[0]

    def add(self, name: str, display: str, password: str, *, admin: bool = False,
            again: bool = False) -> None:  # fmt: skip
        """``again``: a removed user's name is given to the same person as before."""
        kept = Account(display, admin, password_hash(password))  # hashed outside the lock
        with self._lock:
            accounts, removed = self._read()
            if name in accounts or name in RESERVED:
                raise AccountError(f"there is already a user {name}")
            if name in removed and not again:
                raise RemovedError(f"there was a user {name} before, whose jobs are still here")
            if len(accounts) >= MAX_ACCOUNTS:
                raise AccountError(f"at most {MAX_ACCOUNTS} users")
            self._write({**accounts, name: kept}, removed)

    def change(self, name: str, *, display: str | None = None, admin: bool | None = None,
               password: str | None = None) -> bool:  # fmt: skip
        """Changes what is given; False when there is no such account."""
        hashed = None if password is None else password_hash(password)
        with self._lock:
            accounts, removed = self._read()
            if (was := accounts.get(name)) is None:
                return False
            now = replace(was, display=was.display if display is None else display,
                          admin=was.admin if admin is None else admin,
                          password=hashed or was.password)  # fmt: skip
            self._write({**accounts, name: now}, removed)
            return True

    def remove(self, name: str) -> bool:
        with self._lock:
            accounts, removed = self._read()
            if accounts.pop(name, None) is None:
                return False
            self._write(accounts, {*removed, name})
            return True


# ------------------------------------------------------------------------------- the API

_Name = Annotated[str, Field(pattern=NAME)]
_Display = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[^\x00-\x1f\x7f]+$")]
_Password = Annotated[str, Field(min_length=MIN_PASSWORD, max_length=MAX_INPUT)]


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AccountIn(_In):
    name: _Name
    display: _Display
    password: _Password
    admin: bool = False
    again: bool = False  # the same person as the removed user of this name


class AccountChange(_In):
    display: _Display | None = None
    password: _Password | None = None
    admin: bool | None = None


class OwnPassword(_In):
    old: Annotated[str, Field(min_length=1, max_length=MAX_INPUT)]
    new: _Password


def _refused(_: Request, exc: Exception) -> JSONResponse:
    code = status.HTTP_410_GONE if isinstance(exc, RemovedError) else status.HTTP_409_CONFLICT
    return JSONResponse({"detail": str(exc)}, code)


def mount_accounts(
    app: FastAPI,
    accounts: LocalAccounts,
    log: AuditLog,
    *,
    local_admin: LocalAdmin,
    sessions: Sessions,
    throttle: Throttle,
    tokens: Tokens,
    admin: Callable[[Request], str],
) -> None:
    """``/admin/users`` for administrators, and ``/me/password`` for everyone. ``admin``
    returns the request's administrator, or raises 403."""

    app.add_exception_handler(AccountError, _refused)

    def not_self(by: str, name: str) -> None:
        if by == name:
            raise HTTPException(status.HTTP_409_CONFLICT,
                                "another administrator must do this to your account")  # fmt: skip

    def missing(name: str) -> HTTPException:
        return HTTPException(status.HTTP_404_NOT_FOUND, f"no user {name}")

    @app.get("/admin/users")
    def user_list(request: Request) -> list[dict[str, object]]:
        admin(request)
        return [{"name": n, "display": a.display, "admin": a.admin}
                for n, a in accounts.all().items()]  # fmt: skip

    @app.post("/admin/users", status_code=status.HTTP_201_CREATED)
    def user_add(body: AccountIn, request: Request) -> None:
        by = admin(request)
        accounts.add(body.name, body.display, body.password, admin=body.admin,
                     again=body.again)  # fmt: skip
        log.record(by, "user.added", subject={"user": body.name}, detail={"admin": body.admin})

    @app.patch("/admin/users/{name}", status_code=status.HTTP_204_NO_CONTENT)
    def user_change(name: Annotated[str, PathParam(pattern=NAME)], body: AccountChange,
                    request: Request) -> None:  # fmt: skip
        by = admin(request)
        if body.admin is not None or body.password is not None:
            not_self(by, name)
        if not accounts.change(name, display=body.display, admin=body.admin,
                               password=body.password):  # fmt: skip
            raise missing(name)
        sessions.close_user(name)  # what they may do has changed, or who holds the password
        if body.password is not None:
            throttle.passed(name)  # forgotten, then guessed at: let them in with the new one
        log.record(by, "user.changed", subject={"user": name},
                   detail={"admin": body.admin, "password": body.password is not None,
                           "display": body.display})  # fmt: skip

    @app.delete("/admin/users/{name}", status_code=status.HTTP_204_NO_CONTENT)
    def user_remove(name: Annotated[str, PathParam(pattern=NAME)], request: Request) -> None:
        by = admin(request)
        not_self(by, name)
        if not accounts.remove(name):
            raise missing(name)
        sessions.close_user(name)
        for token in tokens.store.tokens(name):  # their agents too
            tokens.store.remove(token.id)
        log.record(by, "user.removed", subject={"user": name})

    @app.post("/me/password", status_code=status.HTTP_204_NO_CONTENT)
    def own_password(body: OwnPassword, request: Request) -> None:
        """A new password for the signed-in user, who gives the old one; their other
        sessions end."""
        name = request.state.user.name
        if throttle.blocked(name):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                                "too many failed tries: try again in 15 minutes")  # fmt: skip
        check = local_admin if name == LOCAL_ADMIN else accounts
        with throttle.checks:
            good = check.authenticate(name, body.old) is not None
        if not good:
            throttle.failed(name)
            log.record(name, "user.password", "refused")
            raise HTTPException(status.HTTP_403_FORBIDDEN, "the old password is wrong")
        throttle.passed(name)
        if name == LOCAL_ADMIN and local_admin.path is not None:
            set_admin_password(local_admin.path, body.new)
        else:
            accounts.change(name, password=body.new)
        sessions.close_user(name, but=request.cookies.get(COOKIE))
        log.record(name, "user.password")


__all__ = ["MAX_ACCOUNTS", "NAME", "Account", "AccountError", "LocalAccounts", "RemovedError",
           "mount_accounts"]  # fmt: skip
