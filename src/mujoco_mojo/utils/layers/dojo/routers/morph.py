# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The optimization dashboard, served inside the Dojo."""

from pathlib import Path
from typing import cast

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse

from mujoco_mojo.utils.log import get_logger

from .. import shared

logger = get_logger(__name__)

router = APIRouter()

from starlette.types import ASGIApp, Receive, Scope, Send


class WSGIPrefixRestorer:
    """Tiny ASGI middleware that restores the prefix stripped by Starlette's mount.

    This ensures the Optuna WSGI app sees the full path it expects.
    """

    def __init__(self, app: ASGIApp, prefix: str) -> None:
        """Wraps an app that expects the mount prefix in its paths."""
        self.app = app
        self.prefix = prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Restores the prefix and passes the request on."""
        if scope["type"] == "http":
            # Restore the prefix (e.g., /api) to the path
            scope["path"] = self.prefix + scope["path"]
        await self.app(scope, receive, send)


class PasswordGuard:
    """ASGI middleware that asks for the Dojo's password in front of a mounted app, which the dependencies of a router never reach."""

    def __init__(self, app: ASGIApp) -> None:
        """Wraps an app."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Requires the password before passing a request on."""
        if scope["type"] == "http":
            shared.require_password(await shared.basic_auth(Request(scope)))
        await self.app(scope, receive, send)


@router.get("/", response_class=HTMLResponse)
async def get_optimizer(request: Request) -> HTMLResponse:
    """Serves the wrapper frame for the Optuna Dashboard."""
    return shared.templates.TemplateResponse(
        request=request, name="morph.html", context={"request": request}
    )


def mount_optuna_engine(app: FastAPI, storage_url: str) -> None:
    """Mounts the Optuna Dashboard as a sub-app at /morph."""
    import warnings

    try:
        import optuna
        import optuna_dashboard
    except ModuleNotFoundError:
        msg = "The `optuna` and `optuna-dashboard` packages are required to view optimization jobs in the Dojo. Install with `uv add mujoco-mojo[optimize]` or `pip install mujoco-mojo[optimize]`"
        logger.exception(msg)
        raise ModuleNotFoundError(msg)

    from a2wsgi import WSGIMiddleware
    from a2wsgi.wsgi_typing import WSGIApp
    from fastapi.staticfiles import StaticFiles

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="optuna_dashboard")

    app.mount(
        "/static",
        StaticFiles(directory=Path(optuna_dashboard.__file__).parent / "public"),
        name="optuna_static",
    )

    # optuna-dashboard returns the standard library's WSGI type, which a2wsgi declares again as its own
    optuna_wsgi = WSGIMiddleware(
        cast(WSGIApp, optuna_dashboard.wsgi(storage=storage_url))
    )
    # its ASGI types are a2wsgi's own too, not Starlette's
    optuna_asgi = cast(ASGIApp, optuna_wsgi)
    for prefix in ("/api", "/dashboard"):
        app.mount(prefix, PasswordGuard(WSGIPrefixRestorer(optuna_asgi, prefix)))
