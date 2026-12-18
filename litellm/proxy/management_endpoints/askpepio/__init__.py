"""AskPepio enterprise control-plane package."""

from __future__ import annotations

from litellm.proxy.management_endpoints.askpepio.endpoints import (
    get_askpepio_auth_service,
    get_askpepio_service,
    router,
)

__all__ = [
    "get_askpepio_auth_service",
    "get_askpepio_service",
    "router",
]

from .gateway_api import router as gateway_router

router.include_router(gateway_router)
