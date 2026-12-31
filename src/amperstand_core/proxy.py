"""Shared HTTP proxy resolver for fetch paths that may be IP-blocked.

`AMPERSTAND_HTTP_PROXY` is the preferred env var (covers YouTube AND article
fetches alike). `AMPERSTAND_YOUTUBE_PROXY` is a legacy alias, and
`AMPERSTAND_PROXY_URL` the name the docs used to give; both are honored so
existing /etc/amperstand/env files don't need to be edited.

`AMPERSTAND_PROXY_URL` comes last: a server that has it next to a working
`AMPERSTAND_YOUTUBE_PROXY` keeps using the proxy it used before the alias
was read.

Format: standard proxy URL — `http://user:pass@host:port` (or `socks5://...`
if httpx[socks] is installed).
"""

from __future__ import annotations

import os

PROXY_ENVS = (
    "AMPERSTAND_HTTP_PROXY",
    "AMPERSTAND_YOUTUBE_PROXY",
    "AMPERSTAND_PROXY_URL",
)


def get_proxy() -> str | None:
    """Return the configured HTTP proxy URL, or None if unset."""
    for env in PROXY_ENVS:
        val = os.environ.get(env, "").strip()
        if val:
            return val
    return None
