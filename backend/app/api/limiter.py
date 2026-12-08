"""
NeuroScan AI - API Rate Limiting Configuration
Provides in-memory rate limiting using slowapi for inference endpoints.
"""

import logging
from slowapi import Limiter
from slowapi.util import get_remote_address

from backend.app.config import settings

logger = logging.getLogger(__name__)

# Process-local in-memory limiter using client remote IP address
limiter = Limiter(
    key_func=get_remote_address,
    enabled=settings.RATE_LIMIT_ENABLED,
)
