"""Geofence and school-network checks for check-in.

Neither check proves where a student is: browser geolocation is reported by
the client and can be spoofed (developer tools, mock-location apps), and an
egress IP only shows which network the request left from. Requiring both,
together with server-side face liveness, raises the cost of cheating; it does
not make it impossible.

Browsers cannot read the Wi-Fi SSID, so "school Wi-Fi" is approximated by the
public egress IP range(s) of the school network, configured as CIDR blocks.
"""

from __future__ import annotations

import ipaddress
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

EARTH_RADIUS_M = 6_371_008.8  # mean Earth radius (IUGG)

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two WGS-84 points."""
    for value, limit in ((lat1, 90), (lat2, 90), (lon1, 180), (lon2, 180)):
        if not math.isfinite(value) or abs(value) > limit:
            raise ValueError("Coordinates are out of range")
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


@dataclass(frozen=True)
class GeoPolicy:
    lat: float
    lon: float
    radius_m: float
    max_accuracy_m: float = 100.0


def check_geofence(policy: GeoPolicy, lat: object, lon: object, accuracy_m: object) -> dict:
    """Return {"status": "OK"|"LOCATION_REQUIRED"|"GPS_INACCURATE"|"OUT_OF_AREA", ...}.

    Browsers report accuracy as a 95%-confidence radius. A fix counts as inside only
    when its distance is within the radius; a coarse fix is rejected outright
    rather than given the benefit of the doubt.
    """
    try:
        lat_f, lon_f, acc_f = float(lat), float(lon), float(accuracy_m)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return {"status": "LOCATION_REQUIRED", "message": "Allow location access to check in."}
    if not (math.isfinite(acc_f) and acc_f >= 0):
        return {"status": "LOCATION_REQUIRED", "message": "Location accuracy is missing."}
    try:
        distance = haversine_m(policy.lat, policy.lon, lat_f, lon_f)
    except ValueError:
        return {"status": "LOCATION_REQUIRED", "message": "Location coordinates are invalid."}
    if acc_f > policy.max_accuracy_m:
        return {"status": "GPS_INACCURATE", "accuracy_m": round(acc_f, 1),
                "message": f"Location is too imprecise ({acc_f:.0f} m > {policy.max_accuracy_m:.0f} m). Enable precise location and retry."}
    if distance > policy.radius_m:
        return {"status": "OUT_OF_AREA", "distance_m": round(distance, 1),
                "message": f"You are {distance:.0f} m from the classroom area (limit {policy.radius_m:.0f} m)."}
    return {"status": "OK", "distance_m": round(distance, 1), "accuracy_m": round(acc_f, 1)}


def parse_cidrs(text: str | Iterable[str] | None) -> list[IPNetwork]:
    """Parse comma/newline separated CIDR blocks. Raises ValueError on any bad entry."""
    if text is None:
        return []
    items = text.replace("\n", ",").split(",") if isinstance(text, str) else list(text)
    networks = []
    for raw in items:
        item = str(raw).strip()
        if item:
            networks.append(ipaddress.ip_network(item, strict=False))
    return networks


def _ip(value: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if not value:
        return None
    try:
        address = ipaddress.ip_address(value.strip().split("%", 1)[0])
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        return address.ipv4_mapped
    return address


def resolve_client_ip(remote_addr: str | None, forwarded_for: str | None, trusted_proxies: Sequence[IPNetwork]) -> str | None:
    """Pick the client address, trusting X-Forwarded-For only behind configured proxies.

    If the TCP peer is not a trusted proxy, the header is ignored (anyone can
    send it). Otherwise walk the header from the right, skipping trusted proxy
    hops, and return the first untrusted address: that is the hop our own
    proxy saw, so a value the client prepended cannot be chosen.
    """
    peer = _ip(remote_addr)
    if peer is None:
        return None
    if not trusted_proxies or not any(peer in net for net in trusted_proxies):
        return str(peer)
    hops = [hop.strip() for hop in (forwarded_for or "").split(",") if hop.strip()]
    for hop in reversed(hops):
        address = _ip(hop)
        if address is None:
            return None  # malformed chain behind a trusted proxy: refuse to guess
        if not any(address in net for net in trusted_proxies):
            return str(address)
    return str(peer)


def check_network(client_ip: str | None, allowed: Sequence[IPNetwork]) -> dict:
    """Return {"status": "OK"|"WRONG_NETWORK"}."""
    address = _ip(client_ip)
    if address is None:
        return {"status": "WRONG_NETWORK", "message": "Could not determine your network address."}
    if any(address.version == net.version and address in net for net in allowed):
        return {"status": "OK"}
    return {"status": "WRONG_NETWORK", "message": "Connect to the school Wi-Fi to check in."}


def evaluate_access(policy: dict | None, client_ip: str | None, lat: object, lon: object, accuracy_m: object) -> dict:
    """Apply a class policy: network first (server-observed), then the client-reported location.

    ``policy`` keys: require_network, allowed_cidrs, require_location, geo_lat,
    geo_lon, geo_radius_m, max_accuracy_m. A missing policy enforces nothing.
    """
    if not policy:
        return {"status": "OK", "checks": []}
    checks = []
    if policy.get("require_network"):
        result = check_network(client_ip, parse_cidrs(policy.get("allowed_cidrs") or ""))
        if result["status"] != "OK":
            return result
        checks.append("NETWORK")
    if policy.get("require_location"):
        geo = GeoPolicy(float(policy["geo_lat"]), float(policy["geo_lon"]), float(policy["geo_radius_m"]),
                        float(policy.get("max_accuracy_m") or 100.0))
        result = check_geofence(geo, lat, lon, accuracy_m)
        if result["status"] != "OK":
            return result
        checks.append("LOCATION")
        return {"status": "OK", "checks": checks, "distance_m": result["distance_m"]}
    return {"status": "OK", "checks": checks}
