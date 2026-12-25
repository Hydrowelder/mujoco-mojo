import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials

import mujoco_mojo.utils.layers.dojo.shared as shared
from mujoco_mojo.__about__ import __version__
from mujoco_mojo.meta import DOCS_ASSETS_DIR
from mujoco_mojo.settings import SENSAI_DISCLOSURE
from mujoco_mojo.utils.log import get_logger

from .favicons import CACHE_DIR as FAVICON_CACHE_DIR
from .favicons import ensure_favicons
from .routers import changelog as changelog_router
from .routers import monitor, morph, mosaic
from .routers import search_offer as search_offer_router
from .routers import sensai_lazy
from .routers import settings as settings_router

logger = get_logger(__name__)

# pydantic-ai (the `sensai` optional dependency group) isn't installed by
# default, so the whole Dojo must still come up without it - only the SensAI
# chat panel goes missing, gated below via `sensai_available`. It is looked
# for and not imported: `sensai_lazy` loads it on the first chat message
_sensai_installed = sensai_lazy.sensai_installed()
if not _sensai_installed:
    logger.warning(
        "SensAI is disabled: install it with `pip install mujoco-mojo[sensai]`."
    )

security = HTTPBasic(auto_error=False)


def validate_dojo_auth(
    credentials: HTTPBasicCredentials = Depends(security),
) -> str | None:
    """
    Checks the provided credentials against the CLI-provided password. Username is ignored (or set to 'mojo'), we just care about the password.
    """
    if not shared.AUTH_PASSWORD:
        return None

    if not credentials or credentials.password != shared.AUTH_PASSWORD:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect Mojo Password",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


def _cleanup_webm_cache(max_age_seconds: float = 86_400) -> None:
    """
    Removes stale GIF→WebM artefacts on startup.

    Cleans two locations: the temp-dir cache (files older than `max_age_seconds`, default 24 h) and any legacy `.mojo_webm.webm` files left in trial directories from before the temp-dir migration.
    """
    import tempfile
    import time
    from pathlib import Path

    # remove stale temp-dir cache entries
    cache_dir = Path(tempfile.gettempdir()) / "mujoco_mojo_webm"
    if cache_dir.is_dir():
        now = time.time()
        for f in cache_dir.iterdir():
            try:
                if now - f.stat().st_mtime > max_age_seconds:
                    f.unlink(missing_ok=True)
            except OSError:
                pass

    # remove legacy in-tree cache files left by older versions of the code
    job = shared.CURRENT_JOB
    if job and (trials_root := job.workdir / "trials").is_dir():
        for legacy in trials_root.rglob("*.mojo_webm.webm"):
            try:
                legacy.unlink(missing_ok=True)
            except OSError:
                pass


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    # prune stale GIF→WebM cache files from previous sessions
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _cleanup_webm_cache)

    # (re)generate raster favicons if light-logo.svg (the docs' logo) has changed since last run
    await loop.run_in_executor(None, ensure_favicons, DOCS_ASSETS_DIR)

    # start the monitor background broadcast task
    broadcast_task = asyncio.create_task(monitor.broadcast_updates())
    yield

    # cleanup on shutdown
    broadcast_task.cancel()

    try:
        await broadcast_task
    except asyncio.CancelledError:
        pass


dojo_app = FastAPI(title="MuJoCo Mojo Dojo", lifespan=lifespan)
# for a Dojo viewed over a slow link. Starlette leaves the status stream (text/event-stream), audio and video uncompressed, so live updates and seeking still work
dojo_app.add_middleware(GZipMiddleware, minimum_size=1000)
dojo_app.mount("/mojo-static", shared.static, name="mojo_static")
dojo_app.mount("/mojo-libraries", shared.libraries, name="mojo_libraries")


def _serve_favicon_asset(filename: str) -> FileResponse:
    """
    Serves one generated favicon file straight from the cache directory (see favicons.py), at its conventional root-level path -- not under /mojo-static, since bookmarks/tab switchers/OS chrome probe these exact well-known paths directly, independent of any <link> tag in the page.
    """
    path = FAVICON_CACHE_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})


@dojo_app.get("/favicon.ico", include_in_schema=False)
async def favicon_ico() -> FileResponse:
    return _serve_favicon_asset("favicon.ico")


@dojo_app.get("/apple-touch-icon.png", include_in_schema=False)
async def apple_touch_icon() -> FileResponse:
    return _serve_favicon_asset("apple-touch-icon.png")


@dojo_app.get("/favicon-32x32.png", include_in_schema=False)
async def favicon_32x32() -> FileResponse:
    return _serve_favicon_asset("favicon-32x32.png")


@dojo_app.get("/favicon-16x16.png", include_in_schema=False)
async def favicon_16x16() -> FileResponse:
    return _serve_favicon_asset("favicon-16x16.png")


@dojo_app.get("/")
async def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/monitor")


@dojo_app.exception_handler(status.HTTP_401_UNAUTHORIZED)
async def auth_exception_handler(request: Request, exc: HTTPException) -> Response:
    """
    Catch 401 errors and render our custom HTML page.
    Crucial: We MUST include the 'WWW-Authenticate' header so the browser
    knows it should still try to show the login popup first.
    """
    return shared.templates.TemplateResponse(
        request=request,
        name="error.html",
        context={
            "request": request,
            "status_code": 401,
            "title": "Access Denied",
            "message": "The Mojo Dojo is currently locked. Correct credentials are required to enter.",
            "button_text": "Try Again",
        },
        status_code=status.HTTP_401_UNAUTHORIZED,
        headers={"WWW-Authenticate": "Basic"},
    )


@dojo_app.exception_handler(status.HTTP_404_NOT_FOUND)
async def not_found_exception_handler(request: Request, exc: HTTPException) -> Response:
    return shared.templates.TemplateResponse(
        request=request,
        name="error.html",
        context={
            "request": request,
            "status_code": 404,
            "title": "Lost in the Void",
            "message": "The page you are looking for was not able to be found.",
        },
        status_code=status.HTTP_404_NOT_FOUND,
    )


dependencies = [Depends(validate_dojo_auth)]
dojo_app.include_router(monitor.router, prefix="/monitor", dependencies=dependencies)
dojo_app.include_router(mosaic.router, prefix="/mosaic", dependencies=dependencies)
dojo_app.include_router(morph.router, prefix="/morph", dependencies=dependencies)
dojo_app.include_router(
    settings_router.router, prefix="/settings", dependencies=dependencies
)
dojo_app.include_router(
    search_offer_router.router, prefix="/search-offer", dependencies=dependencies
)
if _sensai_installed:
    dojo_app.include_router(
        sensai_lazy.router, prefix="/sensai", dependencies=dependencies
    )
dojo_app.include_router(
    changelog_router.router, prefix="/changelog", dependencies=dependencies
)

# read once at import time: unlike the settings.toml-backed globals above,
# whether pydantic-ai is installed can't change without a process restart
shared.template_globals["sensai_available"] = _sensai_installed
shared.template_globals["sensai_disclosure"] = SENSAI_DISCLOSURE
shared.template_globals["mojo_version"] = __version__
