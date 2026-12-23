"""HTTP access to a configured map or image service (SRS FR-CON-002, 003, 006, 009).

A :class:`Connection` is what an administrator configures: a base URL, optionally a user
name and password (HTTP Basic) or a bearer token (a fixed API key, or one obtained with
OAuth2 client credentials and refreshed before it expires), and free-form URL add-ons,
extra query parameters such as an API key or an instance ID appended to every request.
The URL may also be pasted whole, with the user name and password before the host and
the add-ons in its query; they are split out on entry.

:class:`ServiceClient` sends the requests. The rules that keep credentials in:

- Credentials and add-ons go only to the connection's own origin (scheme, host, port).
  A URL on another host, such as a tile template from a capabilities document, is fetched
  without them, so a document cannot send them elsewhere; httpx also drops
  ``Authorization`` on a redirect to another origin.
- Errors, logs and stored metadata name a URL by :func:`redact`, which drops the query,
  the fragment and any user name or password in it.
- Secrets are :class:`pydantic.SecretStr`, which prints as ``**********``.
- httpx and httpcore log no request: their lines hold the whole URL, add-ons included.

HTTP 429 and 503 are retried after the server's ``Retry-After`` (capped), otherwise with
exponential backoff; the remaining quota a provider reports is kept (FR-CON-009).
"""

from __future__ import annotations

import logging
import threading
import time

# Entity declarations are refused before parsing (parse_xml), as defusedxml does.
# nosemgrep: python.lang.security.use-defused-xml.use-defused-xml
import xml.etree.ElementTree as ET
import xml.parsers.expat  # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml
from collections.abc import Callable, Generator, Mapping
from email.utils import parsedate_to_datetime
from http import HTTPStatus
from pathlib import Path
from typing import Annotated, BinaryIO, Final, Literal
from urllib.parse import SplitResult, parse_qsl, unquote, urlsplit, urlunsplit

import httpx
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, SecretStr, model_validator

from georeg import untrusted_json

for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

USER_AGENT: Final = "georeg-connector/0.1"
#: Retries after HTTP 429 or 503, or a dropped connection, before giving up.
RETRIES: Final = 5
BACKOFF_BASE_S: Final = 1.0
#: The longest wait a ``Retry-After`` may ask for; past it the request fails, with the
#: server's wait in the message, rather than holding a job for an hour.
MAX_RETRY_AFTER_S: Final = 120.0
#: A capabilities document or an error body is never larger than this.
MAX_DOCUMENT_BYTES: Final = 16 * 2**20
#: Seconds before a token's expiry at which it is renewed.
TOKEN_MARGIN_S: Final = 60.0
_QUOTA_HEADERS: Final = ("x-ratelimit-remaining", "ratelimit-remaining", "x-quota-remaining")


class ConnectorError(RuntimeError):
    """A service refused, failed or answered with something that is not what was asked."""


class UnreachableError(ConnectorError):
    """The service was not reached, or failed for now: it may answer later."""


#: Told how much of a download is done, 0 to 1; what it raises ends the download.
Progress = Callable[[float], None]


def passing_status(code: int) -> bool:
    """Whether an answer of HTTP status ``code`` may be another one later."""
    return code == HTTPStatus.TOO_MANY_REQUESTS or code >= HTTPStatus.INTERNAL_SERVER_ERROR


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BasicAuth(_Model):
    kind: Literal["basic"] = "basic"
    username: str = Field(min_length=1)
    password: SecretStr


class TokenAuth(_Model):
    """A fixed bearer token, such as an API key a provider issues."""

    kind: Literal["token"] = "token"
    token: SecretStr


class ClientCredentialsAuth(_Model):
    """An OAuth2 client-credentials grant (RFC 6749 section 4.4); the token is renewed
    :data:`TOKEN_MARGIN_S` before it expires."""

    kind: Literal["client_credentials"] = "client_credentials"
    token_url: AnyHttpUrl
    client_id: str = Field(min_length=1)
    client_secret: SecretStr
    scope: str | None = None


class ApiKeyGrantAuth(_Model):
    """An API key exchanged for a short-lived bearer token (Airbus OneAtlas: a Keycloak
    ``grant_type=api_key`` request with ``apikey`` and ``client_id``); the token is
    renewed :data:`TOKEN_MARGIN_S` before it expires."""

    kind: Literal["api_key_grant"] = "api_key_grant"
    token_url: AnyHttpUrl
    client_id: str = Field(default="IDP", min_length=1)
    api_key: SecretStr


Auth = Annotated[
    BasicAuth | TokenAuth | ClientCredentialsAuth | ApiKeyGrantAuth, Field(discriminator="kind")
]


class Connection(_Model):
    """A service as an administrator configured it."""

    url: AnyHttpUrl
    auth: Auth | None = None
    #: Extra query parameters appended to every request to the service's own origin.
    add_ons: dict[str, str] = Field(default_factory=dict)
    #: Requests in flight at once; providers' rate limits are often per second.
    concurrency: int = Field(default=8, ge=1, le=64)
    timeout_s: float = Field(default=60.0, gt=0, le=600)
    #: The provider's other origins that also get the credentials and add-ons (Airbus
    #: OneAtlas signs in once for its search, data and download hosts). Each is named by
    #: an administrator; any other origin gets neither.
    signed_origins: tuple[AnyHttpUrl, ...] = Field(default=(), max_length=10)

    @model_validator(mode="before")
    @classmethod
    def _split_url(cls, data: object) -> object:
        """A URL may be pasted whole, as the service's owner gives it:
        ``https://user:password@host/path?key=value&...``. The user name and password
        become HTTP Basic sign-in and the query's parameters become add-ons, so neither is
        kept in the URL, where messages, logs or metadata could show it."""
        if not isinstance(data, dict) or not isinstance(data.get("url"), str):
            return data
        p = urlsplit(data["url"].strip())
        if p.fragment:
            raise ValueError("the URL must not have a #fragment")
        out = dict(data)
        if p.username is not None or p.password is not None:
            if out.get("auth") is not None:
                raise ValueError("give the user name and password in the URL or in the "
                                 "sign-in fields, not both")  # fmt: skip
            if not p.username or p.password is None:
                raise ValueError("a URL with sign-in needs both user:password@")
            out["auth"] = {"kind": "basic", "username": unquote(p.username),
                           "password": unquote(p.password)}  # fmt: skip
        if p.query:
            add_ons = dict(out.get("add_ons") or {})
            for key, value in parse_qsl(p.query, keep_blank_values=True, strict_parsing=False):
                if add_ons.get(key, value) != value:
                    raise ValueError(f"add-on {key!r} is given twice with different values")
                add_ons[key] = value
            out["add_ons"] = add_ons
        out["url"] = urlunsplit((p.scheme, _netloc(p), p.path or "/", "", ""))
        return out


def redact(url: object) -> str:
    """``url`` without its query, fragment, user name or password: safe for messages,
    logs and stored metadata, since add-ons and keys travel in the query."""
    p = urlsplit(str(url))
    return urlunsplit((p.scheme, _netloc(p), p.path, "", ""))


def _netloc(p: SplitResult) -> str:
    """Host and port, without any user name or password."""
    host = p.hostname or ""
    host = f"[{host}]" if ":" in host else host
    return f"{host}:{p.port}" if p.port else host


def origin(url: str | httpx.URL) -> tuple[str, str, int | None]:
    """(scheme, host, port) with the scheme's default port filled in."""
    u = httpx.URL(str(url))
    return u.scheme, u.host, u.port or {"http": 80, "https": 443}.get(u.scheme)


class _BearerFlow(httpx.Auth):
    """Adds ``Authorization: Bearer`` from ``token()``; on a 401 renews it once."""

    def __init__(self, token: Callable[[bool], str]) -> None:
        self._token = token

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        request.headers["Authorization"] = f"Bearer {self._token(False)}"
        response = yield request
        if response.status_code == 401:
            request.headers["Authorization"] = f"Bearer {self._token(True)}"
            yield request


class _ClientCredentials:
    """Thread-safe token cache for :class:`ClientCredentialsAuth` and :class:`ApiKeyGrantAuth`."""

    def __init__(self, spec: ClientCredentialsAuth | ApiKeyGrantAuth, http: httpx.Client) -> None:
        self._spec, self._http = spec, http
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expires = 0.0

    def __call__(self, renew: bool) -> str:
        with self._lock:
            if renew or self._token is None or time.monotonic() >= self._expires:
                self._token, self._expires = self._fetch()
            return self._token

    def _fetch(self) -> tuple[str, float]:
        s = self._spec
        basic: httpx.Auth | httpx._client.UseClientDefault = httpx.USE_CLIENT_DEFAULT
        if isinstance(s, ApiKeyGrantAuth):
            form = {"grant_type": "api_key", "apikey": s.api_key.get_secret_value(),
                    "client_id": s.client_id}  # fmt: skip
        else:
            form = {"grant_type": "client_credentials"} | ({"scope": s.scope} if s.scope else {})
            basic = httpx.BasicAuth(s.client_id, s.client_secret.get_secret_value())
        try:
            r = self._http.post(str(s.token_url), data=form, auth=basic, follow_redirects=False)
        except httpx.HTTPError as e:
            raise ConnectorError(
                f"token service {redact(s.token_url)}: {type(e).__name__}"
            ) from None
        if r.status_code != 200:
            raise ConnectorError(
                f"token service {redact(s.token_url)} refused the credentials "
                f"(HTTP {r.status_code})"
            )
        try:
            body = r.json()
            token = str(body["access_token"])
            life = float(body.get("expires_in", 3600))
        except (ValueError, KeyError, TypeError):
            raise ConnectorError(f"token service {redact(s.token_url)}: no access_token") from None
        return token, time.monotonic() + max(life - TOKEN_MARGIN_S, 0.0)


class ServiceClient:
    """Requests to one :class:`Connection`. Thread-safe; close it, or use ``with``."""

    def __init__(
        self,
        connection: Connection,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        retries: int = RETRIES,
    ) -> None:
        self.connection = connection
        self._retries = retries
        self._origins = {origin(str(u)) for u in (connection.url, *connection.signed_origins)}
        self._sleep = sleep
        self._http = httpx.Client(
            transport=transport,
            trust_env=transport is None,  # a transport given (site-only): no env proxy
            follow_redirects=True,
            max_redirects=5,
            timeout=httpx.Timeout(connection.timeout_s, connect=min(connection.timeout_s, 30)),
            headers={"User-Agent": USER_AGENT},
            limits=httpx.Limits(max_connections=connection.concurrency),
        )
        self._auth = self._make_auth(connection.auth)
        self._secrets = sorted(_secrets(connection), key=len, reverse=True)
        self._quota_lock = threading.Lock()
        #: The last remaining-quota figure the service reported, if any (FR-CON-009).
        self.quota_remaining: int | None = None

    def _make_auth(self, auth: Auth | None) -> httpx.Auth | None:
        match auth:
            case None:
                return None
            case BasicAuth():
                return httpx.BasicAuth(auth.username, auth.password.get_secret_value())
            case TokenAuth():
                key = auth.token.get_secret_value()
                return _BearerFlow(lambda _renew: key)
            case ClientCredentialsAuth() | ApiKeyGrantAuth():
                return _BearerFlow(_ClientCredentials(auth, self._http))

    def __enter__(self) -> ServiceClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    @property
    def base(self) -> str:
        """The connection's URL ending in ``/``, which relative paths are joined to."""
        return str(self.connection.url).rstrip("/") + "/"

    def own(self, url: str | httpx.URL) -> bool:
        """Whether ``url`` is on the connection's own origin (so gets its credentials)."""
        return origin(url) in self._origins

    def get(
        self, url: str, params: Mapping[str, str | int | float] | None = None
    ) -> httpx.Response:
        """GET ``url`` with ``params``; the connection's add-ons and credentials are added
        when ``url`` is on its origin. A query already in ``url`` is kept, ``params``
        override it, and an add-on never overrides either (OGC keys are compared without
        case). Retries 429, 503 and dropped connections. Raises :class:`ConnectorError`
        for any other status but 200 and 404 (a missing tile)."""
        return self._send("GET", url, params, None)

    def post_json(self, url: str, body: Mapping[str, object]) -> object:
        """POST ``body`` as JSON (a STAC search) and parse the JSON answer, with the
        connection's add-ons and credentials as :meth:`get` adds them; the same retries.
        ConnectorError for any status but 200."""
        r = self._send("POST", url, None, body)
        if r.status_code != 200:
            raise ConnectorError(f"{redact(url)}: {_status_words(r.status_code)}")
        return _json(r, url)

    def _send(
        self,
        method: str,
        url: str,
        params: Mapping[str, str | int | float] | None,
        body: Mapping[str, object] | None,
    ) -> httpx.Response:
        query, auth = self._prepare(url, params)
        where = redact(url)
        for attempt in range(self._retries + 1):
            try:
                r = self._http.request(method, url, params=query or None, json=body, auth=auth)
            except httpx.RequestError as e:
                if attempt == self._retries or isinstance(e, httpx.TooManyRedirects):
                    raise UnreachableError(f"{where}: {_plain(e)}") from None
                self._sleep(BACKOFF_BASE_S * 2**attempt)
                continue
            self._note_quota(r)
            if r.status_code in {429, 503} and attempt < self._retries:
                wait = _retry_after(r) or BACKOFF_BASE_S * 2**attempt
                if wait > MAX_RETRY_AFTER_S:
                    raise ConnectorError(
                        f"{where}: the service asks to wait {wait:.0f} s (HTTP {r.status_code}); "
                        "its rate limit or quota is used up"
                    )
                self._sleep(wait)
                continue
            if r.status_code in {200, 404}:
                return r
            failed = UnreachableError if passing_status(r.status_code) else ConnectorError
            raise failed(f"{where}: {_status_words(r.status_code)}")
        raise AssertionError("unreachable")  # pragma: no cover

    def _prepare(
        self, url: str, params: Mapping[str, str | int | float] | None
    ) -> tuple[dict[str, str], httpx.Auth | None]:
        """The query of a request to ``url`` (its own, then ``params`` over it) and its
        credentials: the connection's add-ons and sign-in only on its own origin."""
        query = _merge_query(
            dict(httpx.URL(url).params), {k: str(v) for k, v in (params or {}).items()}
        )
        if not self.own(url):
            return query, None
        return _merge_query(self.connection.add_ons, query), self._auth

    def stream(
        self,
        url: str,
        sink: BinaryIO,
        max_bytes: int,
        *,
        types: tuple[str, ...] = (),
        progress: Callable[[int], None] | None = None,
    ) -> str:
        """Write the body of ``url`` to ``sink`` as it arrives (credentials only on the
        connection's own origin); its media type. ConnectorError on any status but 200,
        a media type not in ``types`` (when given; before any of the body is read), or a
        body past ``max_bytes``. ``progress(bytes so far)`` after each piece."""
        query, auth = self._prepare(url, None)
        where, written = redact(url), 0
        try:
            with self._http.stream("GET", url, params=query or None, auth=auth) as r:
                self._note_quota(r)
                if r.status_code != 200:
                    raise ConnectorError(f"{where}: {_status_words(r.status_code)}")
                media: str = r.headers.get("content-type", "").split(";")[0].strip().lower()
                if types and media not in types:
                    raise ConnectorError(f"{where}: not {' or '.join(types)}")
                for chunk in r.iter_bytes(1 << 20):
                    written += len(chunk)
                    if written > max_bytes:
                        raise ConnectorError(f"{where}: past the size limit")
                    sink.write(chunk)
                    if progress is not None:
                        progress(written)
        except httpx.RequestError as e:
            raise ConnectorError(f"{where}: {_plain(e)}") from None
        return media

    def download(
        self, url: str, out: Path, max_bytes: int, progress: Callable[[int], None] | None = None
    ) -> int:
        """:meth:`stream` into the file ``out``; the bytes written. ``out`` is removed when
        it fails."""
        try:
            with out.open("wb") as f:
                self.stream(url, f, max_bytes, progress=progress)
                return f.tell()
        except BaseException:
            out.unlink(missing_ok=True)
            raise

    def get_xml(
        self, url: str, params: Mapping[str, str | int | float] | None = None
    ) -> ET.Element:
        """GET an XML document (capabilities) and parse it with entities refused."""
        return parse_xml(self._get_document(url, params).content, redact(url))

    def get_json(self, url: str, params: Mapping[str, str | int | float] | None = None) -> object:
        return _json(self._get_document(url, params), url)

    def _get_document(
        self, url: str, params: Mapping[str, str | int | float] | None
    ) -> httpx.Response:
        r = self.get(url, params)
        if r.status_code == 404:
            raise ConnectorError(f"{redact(url)}: not found (HTTP 404); check the URL")
        return r

    def scrub(self, text: str) -> str:
        """``text`` (a service's error message, which may echo the request) with every
        secret and add-on value of the connection replaced by ``***``."""
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text[:500]

    def _note_quota(self, r: httpx.Response) -> None:
        for h in _QUOTA_HEADERS:
            if (v := r.headers.get(h)) is not None and v.strip().isdigit():
                with self._quota_lock:
                    self.quota_remaining = int(v)
                return


def _json(r: httpx.Response, url: str) -> object:
    if len(r.content) > MAX_DOCUMENT_BYTES:
        raise ConnectorError(f"{redact(url)}: the answer is too large")
    try:
        return untrusted_json.loads(r.content)
    except ValueError:
        raise ConnectorError(f"{redact(url)}: the answer is not JSON") from None


def _merge_query(base: Mapping[str, str], over: Mapping[str, str]) -> dict[str, str]:
    """``base`` with ``over`` on top; a key of ``base`` that ``over`` has in any case is
    dropped, since OGC services read parameter names without case."""
    taken = {k.lower() for k in over}
    return {k: v for k, v in base.items() if k.lower() not in taken} | dict(over)


#: The fields of a sign-in that hold a secret.
SECRET_FIELDS: Final = ("password", "token", "client_secret", "api_key")


def auth_secrets(auth: object) -> dict[str, SecretStr]:
    """The secret fields of a sign-in (none for None), by name."""
    return {k: v for k in SECRET_FIELDS if isinstance(v := getattr(auth, k, None), SecretStr)}


def _secrets(c: Connection) -> set[str]:
    found = {v for v in c.add_ons.values() if v}
    found |= {v.get_secret_value() for v in auth_secrets(c.auth).values()}
    return {s for s in found if len(s) >= 3}


def parse_xml(data: bytes, where: str) -> ET.Element:
    """Parse ``data``, refusing any entity declaration (so nothing is expanded or
    fetched). A DOCTYPE alone is allowed: WMS 1.1.1 capabilities carry one."""
    if len(data) > MAX_DOCUMENT_BYTES:
        raise ConnectorError(f"{where}: the document is too large")

    def refuse(*_: object) -> None:
        raise ConnectorError(f"{where}: the document declares entities, which are refused")

    # A first pass with expat refuses entity declarations; ElementTree then builds the
    # tree (its C parser does not expose expat's handlers).
    scan = xml.parsers.expat.ParserCreate()
    scan.SetParamEntityParsing(xml.parsers.expat.XML_PARAM_ENTITY_PARSING_NEVER)
    scan.EntityDeclHandler = refuse
    scan.UnparsedEntityDeclHandler = refuse
    try:
        scan.Parse(data, True)
        return ET.fromstring(data)  # noqa: S314 (entities refused above)
    except (xml.parsers.expat.ExpatError, ET.ParseError):
        raise ConnectorError(f"{where}: the answer is not valid XML") from None


def local(tag: str) -> str:
    """An element's name without its namespace."""
    return tag.rpartition("}")[2]


def _retry_after(r: httpx.Response) -> float | None:
    v = r.headers.get("retry-after")
    if v is None:
        return None
    v = v.strip()
    if v.isdigit():
        return float(v)
    try:
        return max(parsedate_to_datetime(v).timestamp() - time.time(), 0.0)
    except (TypeError, ValueError):
        return None


def _status_words(status: int) -> str:
    words = {
        400: "the service refused the request (HTTP 400); check the layer, style and format",
        401: "the user name, password or token was refused (HTTP 401)",
        403: "the account may not use this service or layer (HTTP 403)",
        429: "the service's rate limit or quota is used up (HTTP 429)",
        503: "the service is unavailable (HTTP 503)",
    }
    return words.get(status, f"the service answered HTTP {status}")


def _plain(e: httpx.HTTPError) -> str:
    """An httpx error in words, without the URL (which may carry add-ons)."""
    match e:
        case httpx.TimeoutException():
            return "the service did not answer in time"
        case httpx.ConnectError():
            return "could not connect (check the address, the network and the certificate)"
        case httpx.TooManyRedirects():
            return "too many redirects"
        case _:
            return f"the connection failed ({type(e).__name__})"
