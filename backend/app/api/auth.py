"""
NeuroScan AI - API Key Authentication Dependency
Provides constant-time API key validation using FastAPI's APIKeyHeader and secrets.compare_digest.
"""

import logging
import os
import secrets
from typing import Optional

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from backend.app.config import settings

logger = logging.getLogger(__name__)

# FastAPI APIKeyHeader dependency with auto_error=False to allow custom 401 handling
api_key_header = APIKeyHeader(
    name=settings.API_KEY_HEADER_NAME,
    auto_error=False,
    description="API Key required for access to protected inference endpoints",
)


async def verify_api_key(
    api_key: Optional[str] = Security(api_key_header),
) -> Optional[str]:
    """
    Validate the incoming API key against the configured server secret.

    Security guarantees:
    - Never hardcodes secret values in source code.
    - Uses constant-time comparison (secrets.compare_digest) to prevent timing attacks.
    - Never logs API key values or prefixes.
    - Fails safely if authentication is enabled but no server key is configured.
    - Returns HTTP 401 Unauthorized with WWW-Authenticate header on missing or invalid keys.
    """
    if not settings.API_KEY_ENABLED:
        return None

    # Retrieve configured key securely from settings
    configured_key = settings.NEUROSCAN_API_KEY

    # Fail-safe check: If auth is enabled but no key is configured on server, reject all requests
    if not configured_key or not configured_key.strip():
        logger.error(
            "Authentication failed: NEUROSCAN_API_KEY is not configured on the server, but API_KEY_ENABLED is True. Failing closed."
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication is improperly configured on the server. Request rejected.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Check if client provided the API key header
    if not api_key or not api_key.strip():
        logger.warning("Unauthenticated request: missing API key header.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Please provide a valid 'X-API-Key' header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Constant-time comparison to prevent timing attacks
    if not secrets.compare_digest(api_key.encode("utf-8"), configured_key.encode("utf-8")):
        logger.warning("Unauthenticated request: invalid API key provided.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key provided.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return api_key
