"""Request dependencies shared by the routers: auth, rate limits and sessions."""

from __future__ import annotations

import ipaddress
import secrets
from typing import TYPE_CHECKING

from fastapi import HTTPException, Request
from starlette.types import Scope

from ..container import Container
from ..errors import ForbiddenError, PersistenceDisabledError, SessionRequiredError

if TYPE_CHECKING:
    from ..persistence import Persistence, SessionRecord

SESSION_HEADER = "x-session-token"


def get_container(request: Request) -> Container:
    return request.app.state.container


def _bearer(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None


def operator_status(request: Request) -> bool | None:
    """Did the caller prove operator rights?

    True/False when operator auth is configured (a static ``api_auth_token``
    and/or JWT admins); None when nothing is configured. The static token is
    accepted as ``X-API-Key`` or ``Authorization: Bearer`` and compared in
    constant time; a bearer JWT counts if it verifies and its ``sub`` is an
    admin subject.
    """
    c = get_container(request)
    expected = c.settings.api_auth_token
    verifier = c.jwt_verifier
    if not expected and verifier is None:
        return None
    bearer = _bearer(request)
    if expected:
        for candidate in (request.headers.get("x-api-key"), bearer):
            if candidate and secrets.compare_digest(candidate.encode(), expected.encode()):
                return True
    if verifier is not None and bearer:
        claims = verifier.verify(bearer)
        if claims is not None and claims.get("sub") in c.settings.admin_subjects:
            return True
    return False


def require_auth(request: Request) -> None:
    """Reject a missing or wrong credential when operator auth is configured."""
    if operator_status(request) is False:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_auth_unless_demo(request: Request) -> None:
    """Open to visitors on the demo; for the operator only on a private server.

    In demo mode, anonymous visitors may search, ask and use sessions (guarded by the
    rate limits and daily budgets); operator auth then protects only the endpoints that
    change or watch the server, such as /ingest and /metrics. The credential never
    collides with a session: that one has a header of its own, ``X-Session-Token``.
    """
    if get_container(request).settings.demo_mode:
        return
    require_auth(request)


def require_operator(request: Request) -> None:
    """Operator-only endpoints. On the demo they need a proven operator, always."""
    status = operator_status(request)
    if status is True:
        return
    if status is False:
        require_auth(request)  # raises 401
    if get_container(request).settings.demo_mode:
        raise ForbiddenError("operator endpoint called without operator credentials on the demo")


def _address_key(value: str) -> str | None:
    """``value`` as one client, or None if it is not an IP address.

    That is an IPv4 address, or the /64 of an IPv6 one: a single connection usually gets
    a whole /64, and can take a new address in it for every request.
    """
    host = value.strip()
    if host.startswith("["):  # some proxies add the port: [2001:db8::1]:443
        host = host[1:].partition("]")[0]
    elif host.count(":") == 1:  # 203.0.113.9:443
        host = host.partition(":")[0]
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv4Address):
        return str(address)
    if (mapped := address.ipv4_mapped) is not None:
        return str(mapped)
    return str(ipaddress.IPv6Network((int(address), 64), strict=False))


def client_address(scope: Scope, header: str | None, hops: int) -> str:
    """The client of an ASGI request as the key for its limits: an IP address or IPv6 /64.

    With a trusted proxy header configured, the address ``hops`` from the right is used:
    the one the trusted proxy appended, which clients cannot spoof. A proxy may append it
    as a header line of its own, so all lines count. Where no address stands there, the
    peer is used, so that made-up values share one key instead of each being a new client.
    """
    if header:
        name = header.lower().encode("latin-1")
        lines = (v.decode("latin-1") for k, v in scope.get("headers", ()) if k == name)
        addresses = [part for line in lines for part in line.split(",") if part.strip()]
        if len(addresses) >= hops and (key := _address_key(addresses[-hops])):
            return key
    client = scope.get("client")
    return (_address_key(str(client[0])) if client else None) or "unknown"


def client_key(request: Request) -> str:
    """Rate-limit key: see :func:`client_address`."""
    settings = get_container(request).settings
    return client_address(request.scope, settings.forwarded_ip_header, settings.forwarded_ip_hops)


def rate_limit(request: Request) -> None:
    """Spend one token of the caller's demo rate limit (no-op outside demo mode)."""
    c = get_container(request)
    if c.rate_limiter is not None:
        c.rate_limiter.check(client_key(request))


def get_persistence(request: Request) -> Persistence:
    persistence = get_container(request).persistence
    if persistence is None:
        raise PersistenceDisabledError()
    return persistence


def optional_session(request: Request) -> SessionRecord | None:
    """The caller's session if an X-Session-Token is sent; 401 if it is invalid or expired."""
    token = request.headers.get(SESSION_HEADER)
    if not token:
        return None
    session = get_persistence(request).sessions.authenticate(token.strip())
    if session is None:
        raise SessionRequiredError("invalid or expired session token")
    return session


def require_session(request: Request) -> SessionRecord:
    get_persistence(request)  # 503 persistence_disabled beats 401: no token could help
    session = optional_session(request)
    if session is None:
        raise SessionRequiredError("missing session token")
    return session
