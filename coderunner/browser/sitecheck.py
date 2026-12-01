"""What can be learned about a website from outside it, before trusting it with a purchase or a claim.

A site's own logo, footer or "official" badge says nothing about who runs it. What does: how long its domain has
been registered and by whom (RDAP, straight from the registry the IANA bootstrap names), whether its name is a
near-miss of the brand it looks like (rn for m, 0 for o, an extra word or hyphen, an odd ending), and where its
address really leads. These are facts for the agent to weigh, never a verdict: a new domain can be a real shop's
and an old one can be sold. The agent still confirms the address from outside the site (the brand's known pages,
its app store listing, independent sites that link to it) and cross-checks any offer on a second site.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import ipaddress
import socket
import time
import unicodedata
import urllib.parse

import httpx

from ..agent.recovery import reg_host
from .identity import chrome_headers
from .urls import is_local_ip, local_problem

BOOTSTRAP = "https://data.iana.org/rdap/dns.json"
BOOTSTRAP_TTL = 86400
TIMEOUT = 8.0
REDIRECTS = 5
NEW_DAYS = 180              # younger than this, a domain selling a known brand's goods is a warning
CACHE_TTL = 3600
# Endings spam and fake shops are registered under far more than their share, from the registries' own abuse
# reports; a real brand rarely sells there.
ODD_ENDINGS = frozenset({"top", "xyz", "shop", "store", "online", "site", "click", "buzz", "icu", "sbs", "cfd",
                         "rest", "monster", "cyou", "bond", "vip", "live", "lol", "win", "loan", "work"})
# Words a fake shop adds to a brand's name.
BAIT_WORDS = ("official", "outlet", "sale", "deals", "discount", "clearance", "store", "shop", "online", "cheap",
              "offer", "india", "usa", "uk")
# Letters a name can borrow to look like another: what each reads as.
CONFUSED = (("rn", "m"), ("vv", "w"), ("cl", "d"), ("0", "o"), ("1", "l"), ("3", "e"), ("5", "s"), ("i", "l"))

_bootstrap: tuple[float, list] = (0.0, [])
_cache: dict[str, tuple[float, dict]] = {}


def _label(domain: str) -> str:
    """The name part of a registrable domain: nike.com -> nike, amazon.co.in -> amazon."""
    return domain.split(".", 1)[0]


def _plain(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text.lower()) if ch.isalnum())


def _skeleton(text: str) -> str:
    """The name as it reads: rn as m, 0 as o, and so on, hyphens dropped."""
    out = text.lower().replace("-", "")
    for look, reads in CONFUSED:
        out = out.replace(look, reads)
    return out


def _distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def name_flags(host: str, brand: str = "") -> list[str]:
    """What in the address itself looks wrong, plainly worded. Empty when nothing does."""
    flags = []
    domain = reg_host(host)
    label, ending = _label(domain), domain.rsplit(".", 1)[-1]
    if "xn--" in host:
        flags.append("the address uses look-alike letters from another alphabet (it is written as xn--)")
    if ending in ODD_ENDINGS:
        flags.append(f"it ends in .{ending}, where fake shops are common")
    if label.count("-") >= 2:
        flags.append("its name has several hyphens")
    want = _plain(brand)
    if want:
        if label == want or label.replace("-", "") == want:
            return flags
        if _skeleton(label) == _skeleton(want) or (len(want) >= 4 and _distance(label, want) <= 2):
            flags.append(f"{domain} is spelled like {brand} but is not it")
        elif want in label.replace("-", ""):
            extra = label.replace("-", "").replace(want, "")
            bait = next((word for word in BAIT_WORDS if word in extra), "")
            flags.append(f"{domain} adds " + (f'"{bait}"' if bait else f'"{extra}"') + f" to {brand}'s name")
        elif _skeleton(want) in _skeleton(label):
            flags.append(f"{domain} is spelled like {brand} but is not it")
        elif want not in host.replace("-", ""):
            flags.append(f"the address does not carry {brand}'s name")
    return flags


async def _rdap_base(client: httpx.AsyncClient, ending: str) -> str:
    global _bootstrap
    if time.monotonic() - _bootstrap[0] > BOOTSTRAP_TTL or not _bootstrap[1]:
        response = await client.get(BOOTSTRAP)
        response.raise_for_status()
        _bootstrap = (time.monotonic(), response.json().get("services") or [])
    for endings, urls in _bootstrap[1]:
        if ending in endings and urls:
            return next((u for u in urls if u.startswith("https://")), urls[0])
    return ""


def _when(events: list, action: str) -> str:
    for event in events or []:
        if event.get("eventAction") == action and event.get("eventDate"):
            return str(event["eventDate"])[:10]
    return ""


def _registrar(entities: list) -> str:
    for entity in entities or []:
        if "registrar" in (entity.get("roles") or []):
            for item in (entity.get("vcardArray") or [None, []])[1]:
                if item and item[0] == "fn":
                    return str(item[3]).strip().rstrip(".")
    return ""


async def registration(domain: str, client: httpx.AsyncClient) -> dict:
    """{"created", "expires", "registrar"} from the domain's own registry, or {"error"}."""
    try:
        base = await _rdap_base(client, domain.rsplit(".", 1)[-1])
        if not base:
            return {"error": "its registry publishes no registration record"}
        response = await client.get(base.rstrip("/") + "/domain/" + domain, follow_redirects=True)
        if response.status_code == 404:
            return {"error": "the registry has no record of it"}
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return {"error": f"the registry did not answer ({type(exc).__name__})"}
    return {"created": _when(data.get("events"), "registration"), "expires": _when(data.get("events"), "expiration"),
            "registrar": _registrar(data.get("entities"))}


def _blocked(host: str, block: list[str]) -> bool:
    from ..safety.policy import _matches
    return any(_matches(pattern, host) for pattern in block or [])


async def _private(host: str) -> bool:
    """Whether the name is this computer or the local network, by the address it resolves to (a public name can
    point at 192.168.x.x). One that does not resolve is not opened either."""
    if local_problem(host):
        return True
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError:
        return True
    return any(is_local_ip(ipaddress.ip_address(info[4][0].split("%", 1)[0])) for info in infos)


async def lands_on(url: str, client: httpx.AsyncClient, block: list[str] | None = None,
                   private=_private) -> dict:
    """Where the address leads, hop by hop: {"hosts": [...], "final": url} or {"error"}. Every hop is checked
    before it is opened: never this computer or the local network, never a site the owner blocked."""
    hosts, current = [], url
    for _ in range(REDIRECTS + 1):
        host = (urllib.parse.urlsplit(current).hostname or "").lower()
        if not host or local_problem(host) or await private(host):
            return {"hosts": hosts, "error": "it leads to a private or local address, or nowhere"}
        if _blocked(host, block or []):
            return {"hosts": hosts, "error": "it leads to a site you blocked"}
        hosts.append(host)
        try:
            response = await client.get(current, follow_redirects=False)
        except httpx.HTTPError as exc:
            return {"hosts": hosts, "error": f"it did not load ({type(exc).__name__})"}
        if not response.is_redirect:
            return {"hosts": hosts, "final": current, "status": response.status_code}
        current = urllib.parse.urljoin(current, response.headers.get("location", ""))
    return {"hosts": hosts, "error": "it redirects too many times"}


def _age_days(created: str, today: dt.date | None = None) -> int | None:
    try:
        return ((today or dt.date.today()) - dt.date.fromisoformat(created)).days
    except ValueError:
        return None


async def check(url: str, brand: str = "", *, block: list[str] | None = None, transport=None,
                private=_private) -> dict:
    """Facts about a site: its domain, registration, where it leads, and the warnings they raise."""
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if not host or "." not in host:
        return {"error": "not a web address"}
    key = f"{host}|{_plain(brand)}"
    kept = _cache.get(key)
    if kept and time.monotonic() - kept[0] < CACHE_TTL:
        return kept[1]
    domain = reg_host(host)
    async with httpx.AsyncClient(timeout=TIMEOUT, trust_env=False, transport=transport,
                                 headers=chrome_headers()) as client:
        registered, landed = await asyncio.gather(registration(domain, client),
                                                  lands_on(url, client, block, private))
    flags = name_flags(host, brand)
    age = _age_days(registered.get("created", ""))
    if age is not None and age < NEW_DAYS:
        flags.append(f"its domain was registered {age} days ago")
    final_host = (urllib.parse.urlsplit(landed.get("final", "")).hostname or "").lower()
    if final_host and _label(reg_host(final_host)) != _label(domain):      # nike.com -> nike.in is its own
        flags.append(f"it sends visitors on to {reg_host(final_host)}")
    if url.startswith("http://") and not str(landed.get("final", "")).startswith("https://"):
        flags.append("it does not use a secure connection")
    result = {"domain": domain, "registered": registered, "leads_to": landed, "age_days": age, "flags": flags}
    _cache[key] = (time.monotonic(), result)
    return result


def report(result: dict, brand: str = "") -> str:
    """The facts in a few lines for the agent, with what it still has to check itself."""
    if result.get("error"):
        return f"Error: {result['error']}."
    reg = result["registered"]
    lines = [f"Domain: {result['domain']}."]
    if reg.get("error"):
        lines.append(f"Registration: unknown, {reg['error']}.")
    else:
        lines.append("Registered " + (f"{reg['created']} ({result['age_days']} days ago)" if reg.get("created")
                                      else "on an unpublished date")
                     + (f" with {reg['registrar']}" if reg.get("registrar") else "") + ".")
    landed = result["leads_to"]
    if landed.get("error"):
        lines.append(f"Loading it: {landed['error']}.")
    elif len(landed.get("hosts") or []) > 1:
        lines.append("It redirects: " + " -> ".join(landed["hosts"]) + ".")
    lines.append(("Warnings: " + "; ".join(result["flags"]) + ".") if result["flags"] else "No warnings in the "
                 "address or its registration.")
    lines.append("This is not proof either way. Before buying, paying or citing it as the official source, confirm "
                 "the address from outside the site" + (f" ({brand}'s known pages, its app store listing or "
                                                       "Wikipedia page)" if brand else "") +
                 ", and that any price or offer also shows on a second independent site. If you cannot, call the "
                 "site UNVERIFIED in your answer and do not enter details there.")
    return "\n".join(lines)

