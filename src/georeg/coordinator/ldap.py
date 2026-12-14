"""The company AD as a :class:`~georeg.coordinator.auth.Directory` (SRS NFR-SEC-001).

A user's name and password are checked by a simple bind over LDAPS, as
``<name>@<domain>``; then, on that same connection and with the user's own rights, the
directory says whether they belong to the group of users allowed in, and to the group of
administrators. Nested groups count (AD's "in chain" matching rule). The server's
certificate is always checked, against the site's CA when one is given.

The directory's address, domain and groups are deployment settings, read from a JSON file
on the coordinator (never in this repository): ``url`` (``ldaps://…``), ``domain`` (the
UPN suffix), ``base_dn``, ``users_group`` and ``admins_group`` (group DNs), and optionally
``ca_file`` and ``timeout_s``. ldap3 is LGPL-3.0, used unmodified (Lior, 13 Dec 2026).
"""

from __future__ import annotations

import json
import re
import ssl
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from ldap3 import AUTO_BIND_NONE, NONE, SIMPLE, Connection, Server, Tls
from ldap3.core.exceptions import LDAPException
from ldap3.utils.conv import escape_filter_chars

from georeg.coordinator.auth import MAX_INPUT, User

#: An account name as AD's sAMAccountName allows it, short of the odd characters.
_NAME: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
#: AD's matching rule that follows nested groups.
_IN_CHAIN: Final = "1.2.840.113556.1.4.1941"


@dataclass(frozen=True, slots=True)
class LdapSettings:
    url: str
    domain: str
    base_dn: str
    users_group: str
    admins_group: str
    ca_file: Path | None = None
    timeout_s: float = 10.0

    @classmethod
    def read(cls, path: Path) -> LdapSettings:
        """From the deployment's JSON file. ValueError naming the file when it is wrong."""
        try:
            raw: Any = json.loads(path.read_text(encoding="utf-8-sig"))
            s = cls(url=str(raw["url"]), domain=str(raw["domain"]), base_dn=str(raw["base_dn"]),
                    users_group=str(raw["users_group"]),
                    admins_group=str(raw["admins_group"]),
                    ca_file=Path(raw["ca_file"]) if raw.get("ca_file") else None,
                    timeout_s=float(raw.get("timeout_s", 10.0)))  # fmt: skip
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}: not usable AD settings ({exc})") from exc
        if not s.url.lower().startswith("ldaps://"):
            raise ValueError(f"{path.name}: the AD address must be ldaps:// (passwords cross it)")
        return s


class LdapDirectory:
    """Checks passwords against AD over LDAPS."""

    def __init__(self, settings: LdapSettings) -> None:
        self.settings = settings
        ca = None if settings.ca_file is None else str(settings.ca_file)
        tls = Tls(validate=ssl.CERT_REQUIRED, version=ssl.PROTOCOL_TLS_CLIENT, ca_certs_file=ca)
        self.server = Server(settings.url, use_ssl=True, tls=tls, get_info=NONE,
                             connect_timeout=settings.timeout_s)  # fmt: skip

    def authenticate(self, name: str, password: str) -> User | None:
        # An empty password is an anonymous bind, which AD lets through: never try it.
        if not _NAME.fullmatch(name) or not password or len(password) > MAX_INPUT:
            return None
        s = self.settings
        upn = f"{name}@{s.domain}"
        conn = Connection(self.server, user=upn, password=password, authentication=SIMPLE,
                          auto_bind=AUTO_BIND_NONE, receive_timeout=s.timeout_s, read_only=True,
                          raise_exceptions=False)  # fmt: skip
        try:
            if not conn.bind():
                return None
            who = f"(userPrincipalName={escape_filter_chars(upn)})"

            def member(group: str) -> list[Any]:
                rule = f"(memberOf:{_IN_CHAIN}:={escape_filter_chars(group)})"
                conn.search(s.base_dn, f"(&(objectClass=user){who}{rule})",
                            attributes=["displayName"], size_limit=1)  # fmt: skip
                return list(conn.entries)

            admins = member(s.admins_group)
            found = admins or member(s.users_group)
            admin = bool(admins)
            if not found:
                return None
            display = str(found[0].displayName.value or name) if "displayName" in found[0] else name
            return User(name.lower(), display, admin=admin)
        except LDAPException:
            return None  # the directory cannot be reached or refused: not signed in
        finally:
            conn.unbind()


__all__ = ["LdapDirectory", "LdapSettings"]
