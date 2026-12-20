"""Geofences: convert between latitude/longitude and local metres, and find
which named zone a position falls in (point-in-polygon)."""
from __future__ import annotations

import math

from .config import load_property

M_PER_DEG_LAT = 111_320.0


def _origin():
    o = load_property()["origin"]
    return o["lat"], o["lon"]


def to_latlon(x: float, y: float) -> tuple[float, float]:
    lat0, lon0 = _origin()
    lat = lat0 + y / M_PER_DEG_LAT
    lon = lon0 + x / (M_PER_DEG_LAT * math.cos(math.radians(lat0)))
    return lat, lon


def to_xy(lat: float, lon: float) -> tuple[float, float]:
    lat0, lon0 = _origin()
    y = (lat - lat0) * M_PER_DEG_LAT
    x = (lon - lon0) * M_PER_DEG_LAT * math.cos(math.radians(lat0))
    return x, y


def point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    """Ray casting: count how many polygon edges a ray to the right crosses."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def zone_at(lat: float, lon: float) -> str:
    x, y = to_xy(lat, lon)
    for zid, z in load_property()["zones"].items():
        if point_in_polygon(x, y, z["polygon"]):
            return zid
    return "outside"


def zone_centroid(zone: str) -> tuple[float, float]:
    poly = load_property()["zones"][zone]["polygon"]
    return sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)


def zone_polygons_latlon() -> dict[str, list[list[float]]]:
    """For the map: each zone's polygon as [lon, lat] pairs."""
    out = {}
    for zid, z in load_property()["zones"].items():
        out[zid] = [[to_latlon(x, y)[1], to_latlon(x, y)[0]] for x, y in z["polygon"]]
    return out
