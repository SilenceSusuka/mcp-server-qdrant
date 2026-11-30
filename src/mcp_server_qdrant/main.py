import argparse
import hmac
import os
import warnings

from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

# FastMCP 2.x read these names. FastMCP 3 and later only read the new ones,
# so map the old names to the new ones to keep existing setups working.
DEPRECATED_ENV_VARS = {
    "FASTMCP_SERVER_HOST": "FASTMCP_HOST",
    "FASTMCP_SERVER_PORT": "FASTMCP_PORT",
    "FASTMCP_SERVER_DEBUG": "FASTMCP_DEBUG",
}


def apply_deprecated_env_vars() -> None:
    """
    Copy each deprecated FASTMCP_SERVER_* variable to its new name, unless the
    new name is already set. Must run before FastMCP is imported, because
    FastMCP reads its settings from the environment at import time.
    """
    for old_name, new_name in DEPRECATED_ENV_VARS.items():
        if old_name not in os.environ:
            continue
        if new_name not in os.environ:
            os.environ[new_name] = os.environ[old_name]
        # FutureWarning, unlike DeprecationWarning, is shown to end users by default.
        warnings.warn(
            f"{old_name} is deprecated and will be removed in a future release. "
            f"Use {new_name} instead.",
            FutureWarning,
            stacklevel=2,
        )


class BearerAuthMiddleware(BaseHTTPMiddleware):
    """
    Require a constant-time matched ``Authorization: Bearer <token>`` header.

    Only the HTTP transports (``sse``, ``streamable-http``) pass through this
    middleware; stdio never builds an ASGI app. When ``MCP_AUTH_TOKEN`` is unset,
    every request is allowed, preserving the upstream behaviour. The token value
    is never logged.
    """

    def __init__(self, app, token: str | None):
        super().__init__(app)
        self._token = token

    async def dispatch(self, request: Request, call_next):
        if not self._token:
            return await call_next(request)

        auth = request.headers.get("Authorization", "")
        scheme, _, credentials = auth.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            credentials.encode(), self._token.encode()
        ):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return await call_next(request)


def main():
    """
    Main entry point for the mcp-server-qdrant script defined
    in pyproject.toml. It runs the MCP server with a specific transport
    protocol.
    """

    # Parse the command-line arguments to determine the transport protocol.
    parser = argparse.ArgumentParser(description="mcp-server-qdrant")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
    )
    args = parser.parse_args()

    apply_deprecated_env_vars()

    # The default in this deployment is a read-only RAG service: never expose
    # the write tool unless explicitly re-enabled.
    if os.environ.get("QDRANT_READ_ONLY") is None:
        os.environ["QDRANT_READ_ONLY"] = "true"

    # Import is done here to make sure environment variables are loaded
    # only after we make the changes.
    from mcp_server_qdrant.server import mcp

    if args.transport == "stdio":
        mcp.run(transport=args.transport)
        return

    token = os.environ.get("MCP_AUTH_TOKEN")
    middleware = [Middleware(BearerAuthMiddleware, token=token)]
    mcp.run(transport=args.transport, middleware=middleware)
