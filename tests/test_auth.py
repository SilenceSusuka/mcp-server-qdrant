"""Unit tests for the HTTP Bearer authentication middleware.

The middleware guards the ``sse`` and ``streamable-http`` transports. It must
accept a correct ``Authorization: Bearer <token>`` header, reject a missing or
wrong header with a 401, compare the token in constant time, and never log the
token itself.
"""

import asyncio

from mcp_server_qdrant.main import BearerAuthMiddleware


class _CallNext:
    """Stand-in for the downstream ASGI app."""

    def __init__(self):
        self.called = False

    async def __call__(self, request):
        self.called = True
        return {"type": "http.response.start", "status": 200}


class _Request:
    """Minimal stand-in for ``starlette.requests.Request`` used by the middleware."""

    def __init__(self, headers: dict[str, str]):
        self.headers = headers


def _run(middleware, headers):
    call_next = _CallNext()
    request = _Request(headers)
    result = asyncio.run(middleware.dispatch(request, call_next))
    return result, call_next.called


def test_no_token_allows_everything():
    middleware = BearerAuthMiddleware(app=None, token=None)
    result, called = _run(middleware, {})
    assert called
    assert result["status"] == 200


def test_missing_header_is_rejected():
    middleware = BearerAuthMiddleware(app=None, token="s3cret")
    result, called = _run(middleware, {})
    assert not called
    assert result.status_code == 401


def test_wrong_scheme_is_rejected():
    middleware = BearerAuthMiddleware(app=None, token="s3cret")
    result, called = _run(middleware, {"Authorization": "Basic dXNlcjpwYXNz"})
    assert not called
    assert result.status_code == 401


def test_wrong_token_is_rejected():
    middleware = BearerAuthMiddleware(app=None, token="s3cret")
    result, called = _run(middleware, {"Authorization": "Bearer wrong"})
    assert not called
    assert result.status_code == 401


def test_correct_token_is_accepted():
    middleware = BearerAuthMiddleware(app=None, token="s3cret")
    result, called = _run(middleware, {"Authorization": "Bearer s3cret"})
    assert called
    assert result["status"] == 200


def test_scheme_is_case_insensitive():
    middleware = BearerAuthMiddleware(app=None, token="s3cret")
    _, called = _run(middleware, {"Authorization": "bearer s3cret"})
    assert called


def test_extra_spaces_are_still_rejected_without_constant_time_error():
    # partition(" ") splits on the first space only, so extra whitespace becomes
    # part of the credentials and simply does not match.
    middleware = BearerAuthMiddleware(app=None, token="s3cret")
    result, called = _run(middleware, {"Authorization": "Bearer  s3cret"})
    assert not called
    assert result.status_code == 401


def test_empty_token_env_means_no_auth():
    # An explicitly empty token behaves the same as an unset token.
    middleware = BearerAuthMiddleware(app=None, token="")
    result, called = _run(middleware, {})
    assert called
    assert result["status"] == 200
