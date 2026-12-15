import math

import pytest

from fa_edge.location import (GeoPolicy, check_geofence, check_network, evaluate_access, haversine_m, parse_cidrs,
                              resolve_client_ip)

CAMPUS = (21.0130, 105.5270)


# ------------------------------------------------------------------ geofence maths

def test_haversine_zero_and_symmetry():
    assert haversine_m(*CAMPUS, *CAMPUS) == 0
    assert haversine_m(10, 20, 11, 21) == pytest.approx(haversine_m(11, 21, 10, 20))


def test_haversine_one_degree_latitude():
    # 1 degree of latitude on a 6371.0088 km sphere = 111.195 km
    assert haversine_m(0, 0, 1, 0) == pytest.approx(math.pi / 180 * 6_371_008.8, rel=1e-9)


def test_haversine_known_city_pair():
    # Hanoi (21.0285, 105.8542) to Ho Chi Minh City (10.8231, 106.6297): ~1,137 km great-circle.
    assert haversine_m(21.0285, 105.8542, 10.8231, 106.6297) / 1000 == pytest.approx(1137, abs=5)


def test_haversine_antimeridian():
    assert haversine_m(0, 179.9995, 0, -179.9995) == pytest.approx(111.2, abs=0.5)


@pytest.mark.parametrize("bad", [(91, 0, 0, 0), (0, 181, 0, 0), (float("nan"), 0, 0, 0)])
def test_haversine_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        haversine_m(*bad)


def offset(lat, lon, north_m=0.0, east_m=0.0):
    r = 6_371_008.8
    return lat + math.degrees(north_m / r), lon + math.degrees(east_m / (r * math.cos(math.radians(lat))))


POLICY = GeoPolicy(*CAMPUS, radius_m=150, max_accuracy_m=50)


def test_inside_radius():
    lat, lon = offset(*CAMPUS, north_m=100)
    result = check_geofence(POLICY, lat, lon, 20)
    assert result["status"] == "OK" and result["distance_m"] == pytest.approx(100, abs=0.5)


def test_outside_radius():
    lat, lon = offset(*CAMPUS, east_m=200)
    result = check_geofence(POLICY, lat, lon, 10)
    assert result["status"] == "OUT_OF_AREA" and result["distance_m"] == pytest.approx(200, abs=0.5)


def test_boundary_is_inclusive():
    lat, lon = offset(*CAMPUS, north_m=149.9)
    assert check_geofence(POLICY, lat, lon, 5)["status"] == "OK"


def test_inaccurate_fix_rejected_even_if_inside():
    assert check_geofence(POLICY, *CAMPUS, 51)["status"] == "GPS_INACCURATE"


@pytest.mark.parametrize("lat,lon,acc", [(None, None, None), ("x", 1, 1), (1, 1, float("nan")), (95, 0, 5), (1, 1, -3)])
def test_missing_or_invalid_location(lat, lon, acc):
    assert check_geofence(POLICY, lat, lon, acc)["status"] == "LOCATION_REQUIRED"


# ------------------------------------------------------------------ CIDR / network

def test_parse_cidrs_mixed_and_errors():
    nets = parse_cidrs("10.0.0.0/8,\n 192.168.1.5/24, 2001:db8::/32")
    assert [str(n) for n in nets] == ["10.0.0.0/8", "192.168.1.0/24", "2001:db8::/32"]
    assert parse_cidrs("") == [] and parse_cidrs(None) == []
    with pytest.raises(ValueError):
        parse_cidrs("10.0.0.0/33")
    with pytest.raises(ValueError):
        parse_cidrs("not-an-ip")


@pytest.mark.parametrize("ip,expected", [
    ("203.0.113.7", "OK"), ("203.0.113.255", "OK"), ("203.0.114.1", "WRONG_NETWORK"),
    ("2001:db8:1::5", "OK"), ("2001:db9::1", "WRONG_NETWORK"),
    ("::ffff:203.0.113.9", "OK"),  # IPv4-mapped IPv6 from a dual-stack socket
    (None, "WRONG_NETWORK"), ("garbage", "WRONG_NETWORK"),
])
def test_check_network(ip, expected):
    allowed = parse_cidrs("203.0.113.0/24, 2001:db8::/32")
    assert check_network(ip, allowed)["status"] == expected


def test_empty_allow_list_denies():
    assert check_network("10.0.0.1", [])["status"] == "WRONG_NETWORK"


# ------------------------------------------------------------------ proxy headers

PROXY = parse_cidrs("127.0.0.1/32, 10.0.0.0/8")


def test_xff_ignored_without_trusted_proxies():
    assert resolve_client_ip("198.51.100.4", "203.0.113.7", []) == "198.51.100.4"


def test_xff_ignored_when_peer_not_trusted():
    # A student cannot claim the school network by sending the header directly.
    assert resolve_client_ip("198.51.100.4", "203.0.113.7", PROXY) == "198.51.100.4"


def test_xff_used_behind_trusted_proxy():
    assert resolve_client_ip("127.0.0.1", "203.0.113.7", PROXY) == "203.0.113.7"


def test_xff_spoofed_prefix_is_not_chosen():
    # Client sent "X-Forwarded-For: 203.0.113.7"; our proxy appended the real peer.
    assert resolve_client_ip("127.0.0.1", "203.0.113.7, 198.51.100.4", PROXY) == "198.51.100.4"


def test_xff_skips_chain_of_trusted_proxies():
    assert resolve_client_ip("127.0.0.1", "198.51.100.4, 10.1.2.3", PROXY) == "198.51.100.4"


def test_xff_malformed_behind_proxy_refused():
    assert resolve_client_ip("127.0.0.1", "unknown", PROXY) is None


def test_bad_remote_addr():
    assert resolve_client_ip(None, None, []) is None


# ------------------------------------------------------------------ combined policy

FULL = {"require_network": 1, "allowed_cidrs": "203.0.113.0/24", "require_location": 1,
        "geo_lat": CAMPUS[0], "geo_lon": CAMPUS[1], "geo_radius_m": 150, "max_accuracy_m": 50}


def test_policy_none_allows():
    assert evaluate_access(None, None, None, None, None)["status"] == "OK"


def test_policy_network_checked_before_location():
    assert evaluate_access(FULL, "198.51.100.1", 0, 0, 5)["status"] == "WRONG_NETWORK"


def test_policy_location_after_network():
    assert evaluate_access(FULL, "203.0.113.2", 0, 0, 5)["status"] == "OUT_OF_AREA"


def test_policy_all_ok():
    result = evaluate_access(FULL, "203.0.113.2", *CAMPUS, 5)
    assert result["status"] == "OK" and result["checks"] == ["NETWORK", "LOCATION"]


def test_policy_only_network():
    policy = dict(FULL, require_location=0)
    assert evaluate_access(policy, "203.0.113.2", None, None, None)["status"] == "OK"
