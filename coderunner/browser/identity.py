"""Desktop Chrome HTTP headers for web_read and host timezone/locale helpers.

Lightweight static HTTP fetches (`web_read`) use realistic desktop Chrome headers.
Real browsers (the sandbox's Linux Chrome and the app's Mac Electron browser) are
never spoofed with cross-OS User-Agents, forged Sec-CH-UA brands, or prototype
monkey-patches, because anti-bot detectors (Cloudflare Turnstile, Fingerprint)
flag those mismatches as browser tampering / anti-detect tooling. For the sandbox
VM, only native CDP locale and timezone sync are applied so the container matches
the owner's IP geolocation without altering browser identity.
"""

from __future__ import annotations

import os
import pathlib
import re
from typing import Any

DEFAULT_CHROME_FULL = "136.0.0.0"
DEFAULT_CHROME_MAJOR = "136"
MAC_PLATFORM_VERSION = "15.4.0"
DEFAULT_ACCEPT_LANGUAGE = "en-US,en;q=0.9"
DEFAULT_LOCALE = "en-US"

# Chromium's own GREASE brand rotation for Sec-CH-UA (embedder_support::GetUserAgentBrandList).
_GREASE_BRANDS = (
    ("Not(A:Brand", "99"),
    ("Not/A)Brand", "8"),
    ("Not;A=Brand", "24"),
)

_VERSION_RE = re.compile(r"(?:Chrome|HeadlessChrome|Chromium)/(\d+)(?:\.(\d+)\.(\d+)\.(\d+))?")
_BARE_VERSION_RE = re.compile(r"^(\d{2,4})(?:\.(\d+)\.(\d+)\.(\d+))?$")


def parse_chrome_version(product_or_ua: str | None) -> tuple[str, str]:
    """Return (full_version, major_version) from a CDP Browser.getVersion product or UA string."""
    text = str(product_or_ua or "").strip()
    m = _VERSION_RE.search(text) or _BARE_VERSION_RE.match(text)
    if not m:
        return DEFAULT_CHROME_FULL, DEFAULT_CHROME_MAJOR
    major = m.group(1)
    if m.group(2) is not None:
        full = f"{major}.{m.group(2)}.{m.group(3)}.{m.group(4)}"
    else:
        full = f"{major}.0.0.0"
    return full, major


def desktop_user_agent(product_or_ua: str | None = None) -> str:
    """Standard reduced desktop macOS Chrome User-Agent matching the actual Chrome major version."""
    _, major = parse_chrome_version(product_or_ua)
    return (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        f"AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{major}.0.0.0 Safari/537.36"
    )


def _grease_brand(major: str) -> tuple[str, str]:
    try:
        idx = int(major) % len(_GREASE_BRANDS)
    except ValueError:
        idx = 0
    return _GREASE_BRANDS[idx]


def chrome_identity(product_or_ua: str | None = None, *, accept_language: str | None = None) -> dict[str, Any]:
    """Build CDP Emulation.setUserAgentOverride parameters for a regular desktop Chrome."""
    full, major = parse_chrome_version(product_or_ua)
    grease_name, grease_ver = _grease_brand(major)
    brands = [
        {"brand": "Chromium", "version": major},
        {"brand": "Google Chrome", "version": major},
        {"brand": grease_name, "version": grease_ver},
    ]
    full_list = [
        {"brand": "Chromium", "version": full},
        {"brand": "Google Chrome", "version": full},
        {"brand": grease_name, "version": f"{grease_ver}.0.0.0"},
    ]
    # CDP Emulation.setUserAgentOverride expects bare comma-separated language codes ("en-US,en")
    # because Chromium automatically formats ;q= weights on the Accept-Language header.
    cdp_lang = (accept_language or host_accept_language()).split(";", 1)[0]
    if "," not in cdp_lang:
        cdp_lang = "en-US,en"
    return {
        "userAgent": desktop_user_agent(full),
        "acceptLanguage": cdp_lang,
        "platform": "MacIntel",
        "userAgentMetadata": {
            "brands": brands,
            "fullVersionList": full_list,
            "fullVersion": full,
            "platform": "macOS",
            "platformVersion": MAC_PLATFORM_VERSION,
            "architecture": "arm",
            "model": "",
            "mobile": False,
            "bitness": "64",
            "wow64": False,
        },
    }


def chrome_headers(product_or_ua: str | None = None, *, accept_language: str | None = None) -> dict[str, str]:
    """Realistic top-level Chrome navigation HTTP headers for lightweight HTTP fetches (web_read)."""
    ident = chrome_identity(product_or_ua, accept_language=accept_language)
    brands = ident["userAgentMetadata"]["brands"]
    sec_ch_ua = ", ".join(f'"{b["brand"]}";v="{b["version"]}"' for b in brands)
    return {
        "User-Agent": ident["userAgent"],
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": accept_language or host_accept_language(),
        "Sec-CH-UA": sec_ch_ua,
        "Sec-CH-UA-Mobile": "?0",
        "Sec-CH-UA-Platform": '"macOS"',
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Upgrade-Insecure-Requests": "1",
    }


def host_timezone() -> str | None:
    """Detect the host Mac/Linux IANA timezone (e.g. 'America/Los_Angeles') so the VM matches the owner's IP."""
    tz = (os.environ.get("TZ") or "").strip().lstrip(":")
    if tz and "/" in tz and not tz.startswith("/"):
        return tz
    localtime = pathlib.Path("/etc/localtime")
    try:
        resolved = str(localtime.resolve())
        marker = "zoneinfo/"
        if marker in resolved:
            zone = resolved.split(marker, 1)[1].strip()
            if zone and "/" in zone:
                return zone
    except OSError:
        pass
    etc_tz = pathlib.Path("/etc/timezone")
    try:
        if etc_tz.is_file():
            zone = etc_tz.read_text(encoding="utf-8").strip()
            if zone and "/" in zone:
                return zone
    except OSError:
        pass
    return None


def host_accept_language() -> str:
    """Return a clean desktop Accept-Language header matching the host locale when standard, else en-US."""
    raw = (os.environ.get("LANG") or os.environ.get("LC_ALL") or "").split(".", 1)[0].strip()
    if raw and raw.upper() not in ("C", "POSIX") and "_" in raw:
        lang, region = raw.split("_", 1)
        if len(lang) == 2 and len(region) == 2 and lang.isalpha() and region.isalpha():
            tag = f"{lang.lower()}-{region.upper()}"
            if tag == "en-US":
                return DEFAULT_ACCEPT_LANGUAGE
            return f"{tag},{lang.lower()};q=0.9,en-US;q=0.8,en;q=0.7"
    return DEFAULT_ACCEPT_LANGUAGE
