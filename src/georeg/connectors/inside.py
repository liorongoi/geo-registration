"""Map-service requests kept inside the site's networks (SRS NFR-SEC-005, restricted mode:
no outbound network connections).

:func:`transport` gives a :class:`~georeg.connectors.http.ServiceClient` a transport that
reaches only addresses on the site's networks. The name is looked up once per connection,
every address checked, and the connection made to the checked address (TLS still checks
the name), so a name that changes after the check cannot lead outside. Redirects and token
services go through the same check. Proxies the environment names are not used (its CA
bundle is).
"""

from __future__ import annotations

import functools
import ipaddress
import socket
import ssl
from collections.abc import Callable, Iterable
from typing import Any

import httpcore
import httpx

from georeg.connectors.http import Connection, ConnectorError

Address = ipaddress.IPv4Address | ipaddress.IPv6Address
Networks = tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]
Resolve = Callable[[str], list[str]]


class OutsideError(ConnectorError):
    """A service outside the site's networks, in restricted mode."""


def networks(texts: Iterable[str]) -> Networks:
    """The networks ``texts`` name (10.0.0.0/8); ValueError names a wrong one."""
    return tuple(ipaddress.ip_network(n, strict=False) for n in texts)


def address_of(text: str) -> Address | None:
    """The IP address ``text`` names (an IPv4-mapped IPv6 one as IPv4), else None."""
    try:
        address = ipaddress.ip_address(text.strip().strip("[]"))
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def local_or_in(client: str, nets: Networks) -> bool:
    """Whether ``client`` (an address) is this machine's own or in one of ``nets``."""
    address = address_of(client)
    return address is not None and (address.is_loopback or any(address in n for n in nets))


def resolve(host: str) -> list[str]:
    """Every address ``host`` resolves to."""
    return sorted({str(info[4][0]) for info in socket.getaddrinfo(host, None)})


def addresses(host: str, site: Networks, lookup: Resolve = resolve) -> list[str]:
    """``host``'s addresses, when every one is on ``site``; OutsideError otherwise."""
    literal = address_of(host)
    try:
        found = [literal] if literal else [address_of(a) for a in lookup(host)]
    except OSError:
        raise OutsideError(f"{host} cannot be found on this network") from None
    checked = [a for a in found if a is not None]
    if not checked:
        raise OutsideError(f"{host} cannot be found on this network")
    for a in checked:
        if not any(a in n for n in site):
            raise OutsideError(f"{host} ({a}) is outside the site's networks: restricted "
                               "mode makes no outbound connections")  # fmt: skip
    return [str(a) for a in checked]


class _Checked(httpcore.NetworkBackend):
    def __init__(self, inner: httpcore.NetworkBackend, site: Networks, lookup: Resolve) -> None:
        self._inner, self._site, self._lookup = inner, site, lookup

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        [first, *_] = addresses(host, self._site, self._lookup)
        return self._inner.connect_tcp(first, port, timeout=timeout,
                                       local_address=local_address,
                                       socket_options=socket_options)  # fmt: skip

    def connect_unix_socket(self, *_: Any, **__: Any) -> httpcore.NetworkStream:
        raise OutsideError("a map service is reached over the network only")

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


@functools.cache
def _ssl() -> ssl.SSLContext:
    """One TLS context for every guarded client: the CA bundle is read once."""
    return httpx.create_ssl_context(trust_env=True)  # the site's own CA


class _Guarded(httpx.HTTPTransport):
    def __init__(self, site: Networks, lookup: Resolve, max_connections: int) -> None:
        super().__init__(trust_env=False, verify=_ssl(), limits=httpx.Limits(max_connections=1))
        self._pool = httpcore.ConnectionPool(
            ssl_context=_ssl(), max_connections=max_connections,
            network_backend=_Checked(httpcore.SyncBackend(), site, lookup),
        )  # fmt: skip


def transport(
    connection: Connection, site: Networks | None, lookup: Resolve = resolve
) -> httpx.BaseTransport | None:
    """A transport for ``connection`` that reaches only ``site`` (None: no limit)."""
    return None if site is None else _Guarded(site, lookup, connection.concurrency)
