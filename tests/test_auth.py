"""Who may call what: the operator's credentials, and which routes need them."""

from __future__ import annotations

import hashlib
import hmac
import re
import time
import types
from uuid import UUID

import fastapi.routing
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from jwt.utils import base64url_encode

from scrag.auth import JWTVerifier, build_verifier

from .conftest import make_client, make_container

SECRET = "test-jwt-secret-that-is-long-enough-for-hs256"
ADMIN = "11111111-2222-3333-4444-555555555555"


def _token(sub=ADMIN, *, key=SECRET, alg="HS256", **claims):
    payload = {"sub": sub, "aud": "authenticated", "exp": int(time.time()) + 300, **claims}
    return jwt.encode(payload, key, algorithm=alg)


@pytest.fixture
def admin_app(settings, tmp_path):
    settings.docs_dir.mkdir(parents=True)
    (settings.docs_dir / "a.txt").write_text("rag retrieval generation", encoding="utf-8")
    container = make_container(
        settings, demo_mode=True, auth_jwt_secret=SECRET, admin_subjects=[ADMIN]
    )
    return make_client(container)


def _ingest(client, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post("/api/v1/ingest", json={"reset": True}, headers=headers)


def test_admin_jwt_grants_operator_rights_on_the_demo(admin_app):
    with admin_app as client:
        assert _ingest(client, _token()).status_code == 200


@pytest.mark.parametrize(
    "token",
    [
        _token(sub="someone-else"),  # valid user, not an admin
        _token(exp=int(time.time()) - 3600),  # expired
        _token(aud="anon"),  # wrong audience
        _token(key="a-different-secret-that-is-also-long-enough"),  # forged
        "not-a-jwt",
    ],
)
def test_invalid_or_non_admin_jwts_are_rejected(admin_app, token):
    with admin_app as client:
        response = _ingest(client, token)
    assert response.status_code == 401


def test_missing_credentials_are_rejected(admin_app):
    with admin_app as client:
        assert _ingest(client).status_code == 401


def test_issuer_is_checked_when_configured():
    verifier = JWTVerifier(secret=SECRET, issuer="https://x.supabase.co/auth/v1")
    assert verifier.verify(_token(iss="https://x.supabase.co/auth/v1"))["sub"] == ADMIN
    assert verifier.verify(_token(iss="https://evil.example/auth/v1")) is None
    assert verifier.verify(_token()) is None  # iss missing


def test_jwks_verification_rejects_algorithm_confusion():
    private = ec.generate_private_key(ec.SECP256R1())
    public = private.public_key()
    jwks = types.SimpleNamespace(
        get_signing_key_from_jwt=lambda token: types.SimpleNamespace(key=public)
    )
    verifier = JWTVerifier(jwks_client=jwks)
    assert verifier.verify(_token(key=private, alg="ES256"))["sub"] == ADMIN

    # The classic attack: an HS256 token whose HMAC key is the (public) PEM key.
    # PyJWT refuses to create one, so it is assembled by hand.
    pem = public.public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    header = base64url_encode(b'{"alg":"HS256","typ":"JWT"}')
    body = base64url_encode(f'{{"sub":"{ADMIN}","aud":"authenticated","exp":9999999999}}'.encode())
    signature = base64url_encode(hmac.new(pem, header + b"." + body, hashlib.sha256).digest())
    confused = (header + b"." + body + b"." + signature).decode()
    assert verifier.verify(confused) is None


def test_verifier_is_only_built_when_admins_and_keys_are_configured(settings):
    assert build_verifier(settings) is None
    settings.auth_jwt_secret = SECRET
    settings.admin_subjects = [ADMIN]
    assert isinstance(build_verifier(settings), JWTVerifier)


# --- every route has a decision about auth ---------------------------------------------------
# What a private server (operator auth, demo mode off) answers without the operator's credential:
# nothing here starts work, stores anything or shows a document. A new route that is not refused
# fails the test until it is added here.
OPEN = {
    ("GET", "/health"),  # the host's probes have no credential
    ("GET", "/api/v1/health"),
    ("GET", "/demo"),  # what the web UI asks first: which features there are
    ("GET", "/api/v1/demo"),
    ("GET", "/"),  # redirects to the documentation, which is the same on every server
    ("GET", "/docs"),
    ("GET", "/docs/oauth2-redirect"),
    ("GET", "/redoc"),
    ("GET", "/openapi.json"),
}
# What stays with the operator when demo mode opens the rest to visitors.
OPERATOR_ONLY = {
    ("POST", "/ingest"),
    ("POST", "/api/v1/ingest"),
    ("GET", "/metrics"),
    ("GET", "/api/v1/metrics"),
    ("GET", "/api/v1/admin/stats"),
}
TOKEN_AUTH = {"api_auth_token": "op-token"}
JWT_AUTH = {"auth_jwt_secret": SECRET, "admin_subjects": [ADMIN]}


@pytest.mark.parametrize(
    ("half", "missing"),
    [
        ({"auth_jwt_secret": SECRET}, "SCRAG_ADMIN_SUBJECTS"),
        ({"auth_jwks_url": "https://auth.example/jwks.json"}, "SCRAG_ADMIN_SUBJECTS"),
        ({"admin_subjects": [ADMIN]}, "SCRAG_AUTH_JWKS_URL or SCRAG_AUTH_JWT_SECRET"),
    ],
)
def test_half_of_the_jwt_settings_do_not_leave_a_server_open(settings, half, missing):
    def verifier(**more):
        return build_verifier(settings.model_copy(update=half | more))

    with pytest.raises(ValueError, match=f"would be open: set {missing}"):
        verifier()
    # Something else protects these.
    assert verifier(api_auth_token="secret") is None
    assert verifier(demo_mode=True) is None


def _routes(app):
    """Method and path of every route, also of those that newer versions of FastAPI nest."""
    flat = getattr(fastapi.routing, "iter_route_contexts", iter)(app.routes)
    return {(m, r.path) for r in flat for m in (r.methods or {"GET"}) if m != "HEAD"}


def _refused(client, headers=None):
    """The routes that ask for the operator's credential when they are called with ``headers``."""
    refused = set()
    for method, path in _routes(client.app):
        url = re.sub(r"{[^}]+}", str(UUID(int=0)), path)
        response = client.request(method, url, headers=headers, follow_redirects=False)
        if response.status_code == 401 and response.json()["error"] == "unauthorized":
            refused.add((method, path))
    return refused


@pytest.mark.parametrize("auth", [TOKEN_AUTH, JWT_AUTH], ids=["token", "jwt"])
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-API-Key": "wrong"},
        {"Authorization": "Bearer wrong"},
        {"X-Session-Token": "scs_" + "a" * 43},  # a session is no operator
    ],
    ids=["nothing", "wrong key", "wrong bearer", "session only"],
)
def test_every_route_of_a_private_server_needs_the_operator_unless_it_is_listed(
    settings, sample_chunks, auth, headers
):
    with make_client(make_container(settings, sample_chunks, **auth)) as client:
        assert _routes(client.app) - _refused(client, headers) == OPEN


@pytest.mark.parametrize(
    ("auth", "headers"),
    [
        (TOKEN_AUTH, {"X-API-Key": "op-token"}),
        (TOKEN_AUTH, {"Authorization": "Bearer op-token"}),
        (JWT_AUTH, {"Authorization": f"Bearer {_token()}"}),
    ],
    ids=["key", "bearer", "jwt"],
)
def test_the_operator_may_call_every_route_of_a_private_server(
    settings, sample_chunks, auth, headers
):
    with make_client(make_container(settings, sample_chunks, **auth)) as client:
        assert _refused(client, headers) == set()


@pytest.mark.parametrize("auth", [TOKEN_AUTH, JWT_AUTH], ids=["token", "jwt"])
def test_visitors_of_the_demo_need_no_credential(settings, sample_chunks, auth):
    container = make_container(
        settings, sample_chunks, demo_mode=True, demo_flood_burst=1_000, **auth
    )
    with make_client(container) as client:
        assert _refused(client) == OPERATOR_ONLY


def test_a_server_without_operator_auth_is_open(settings, sample_chunks):
    with make_client(make_container(settings, sample_chunks)) as client:
        assert _refused(client) == set()
