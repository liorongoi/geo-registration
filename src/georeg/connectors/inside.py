"""Map-service requests kept inside the site's networks (SRS NFR-SEC-005, restricted mode:
no outbound network connections).

:func:`keep_inside` names the site's networks for this process; every
:class:`~georeg.connectors.http.ServiceClient` made afterwards reaches only addresses on
them. The name is looked up once per connection, every address checked, and the
connection made to the checked address (TLS still checks the name), so a name that changes
after the check cannot lead outside. Redirects and token services go through the same
check. Proxies the environment names are not used (its CA bundle is). The limit covers the
coordinator (``serve``); ``georeg reference`` commands an operator runs reach what they
are told to.
"""

from __future__ import annotations

import ipaddress
import socket
import threading
from collections.abc import Callable, Iterable
from typing import Any

import httpcore
import httpx

from georeg.connectors.http import ConnectorError

Address = ipaddress.IPv4Address | ipaddress.IPv6Address
Networks = tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]

_lock = threading.Lock()
_site: Networks | None = None


class OutsideError(ConnectorError):
    """A service outside the site's networks, in restricted mode."""


def keep_inside(networks: Iterable[str] | None) -> None:
    """Keep this process's map-service requests on ``networks`` (None: no limit)."""
    global _site  # noqa: PLW0603 (the deployment's mode, set once at start)
    with _lock:
        _site = None if networks is None else tuple(
            ipaddress.ip_network(n, strict=False) for n in networks)  # fmt: skip


def site() -> Networks | None:
    """The networks requests are kept on, or None."""
    return _site


def _address(text: str) -> Address | None:
    try:
        a = ipaddress.ip_address(text.strip().strip("[]"))
    except ValueError:
        return None
    if isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped is not None:
        return a.ipv4_mapped
    return a


def _resolve(host: str) -> list[str]:
    return sorted({str(info[4][0]) for info in socket.getaddrinfo(host, None)})


def addresses(host: str, networks: Networks,
              resolve: Callable[[str], list[str]] = _resolve) -> list[str]:  # fmt: skip
    """``host``'s addresses, when every one is on ``networks``; OutsideError otherwise."""
    literal = _address(host)
    try:
        found = [literal] if literal else [_address(a) for a in resolve(host)]
    except OSError:
        raise OutsideError(f"{host} cannot be found on this network") from None
    checked = [a for a in found if a is not None]
    if not checked:
        raise OutsideError(f"{host} cannot be found on this network")
    for a in checked:
        if not any(a in n for n in networks):
            raise OutsideError(f"{host} ({a}) is outside the site's networks: restricted "
                               "mode makes no outbound connections")  # fmt: skip
    return [str(a) for a in checked]


class _Checked(httpcore.NetworkBackend):
    def __init__(self, inner: httpcore.NetworkBackend, networks: Networks,
                 resolve: Callable[[str], list[str]]) -> None:  # fmt: skip
        self._inner, self._networks, self._resolve = inner, networks, resolve

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        [first, *_] = addresses(host, self._networks, self._resolve)
        return self._inner.connect_tcp(first, port, timeout=timeout,
                                       local_address=local_address,
                                       socket_options=socket_options)  # fmt: skip

    def connect_unix_socket(self, *_: Any, **__: Any) -> httpcore.NetworkStream:
        raise OutsideError("a map service is reached over the network only")

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


class _Guarded(httpx.HTTPTransport):
    def __init__(self, networks: Networks, resolve: Callable[[str], list[str]],
                 limits: httpx.Limits) -> None:  # fmt: skip
        super().__init__(trust_env=False, limits=limits)
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(trust_env=True),  # the site's own CA
            max_connections=limits.max_connections,
            network_backend=_Checked(httpcore.SyncBackend(), networks, resolve),
        )


def transport(
    limits: httpx.Limits, resolve: Callable[[str], list[str]] = _resolve
) -> httpx.BaseTransport | None:
    """A transport that reaches only the site's networks, or None when no limit is set."""
    networks = _site
    return None if networks is None else _Guarded(networks, resolve, limits)
