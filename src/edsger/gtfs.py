"""Transit networks built from GTFS feeds, for the Spiess & Florian assignment.

`from_gtfs` reads a GTFS feed, selects the trips of a time period on a given
date, and builds the frequency-based network expected by
`HyperpathGenerating`:

- one vertex per stop,
- for each line (the trips of a route with the same sequence of stops) and
  each of its stops, a departure vertex (on board, leaving the stop) and an
  arrival vertex (on board, arriving at the stop),
- boarding edges, from a stop to the departure vertices of the lines serving
  it, with the frequency of the line (divided by the waiting factor, see
  `from_gtfs`): the waiting time is computed by the assignment,
- ride edges, from the departure vertex of a stop to the arrival vertex of
  the next stop, with the mean running time of the trips,
- dwell edges, from the arrival to the departure vertex of an intermediate
  stop, with the mean dwell time,
- alighting edges, from the arrival vertices to the stop,
- walking edges between the stops closer than a given distance,
- optionally, zones, connected to the nearby stops by walking edges. Each
  zone has an origin vertex, with edges to the stops, and a destination
  vertex, with edges from the stops, so that no path goes through a zone.

All the times are in seconds and the frequencies in vehicles per second.
"""

from __future__ import annotations

import datetime as _dt
import io
import os
import warnings
import zipfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["TransitNetwork", "from_gtfs"]

_EARTH_RADIUS = 6_371_000.0  # meters
_ID_COLUMNS = {"stop_id", "trip_id", "route_id", "service_id", "direction_id"}
_TABLES = [
    "stops",
    "routes",
    "trips",
    "stop_times",
    "calendar",
    "calendar_dates",
    "frequencies",
]
_REQUIRED_TABLES = {"stops", "routes", "trips", "stop_times"}
_LINE_COLUMNS = [
    "line_id",
    "route_id",
    "direction_id",
    "route_short_name",
    "route_type",
    "n_stops",
    "n_trips",
    "freq",
    "headway",
]
_EDGE_COLUMNS = [
    "tail",
    "head",
    "trav_time",
    "freq",
    "kind",
    "line_id",
    "from_stop_id",
    "to_stop_id",
]


# reading ------------------------------------------------------------------- #


def _read_csv(source) -> pd.DataFrame:
    """A GTFS table, with all the values as strings (the identifiers keep
    their leading zeros) and the empty values as missing."""
    df = pd.read_csv(source, dtype=str, keep_default_na=False, na_values=[""])
    # some feeds have spaces in the header, or a byte order mark
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    return df


def _tables_from_dict(feed: dict, names: list[str]) -> dict[str, pd.DataFrame]:
    tables = {}
    for name in names:
        if name in feed:
            df = feed[name].copy()
            df.columns = [str(c) for c in df.columns]
            # identifiers as strings, as when they are read from the files
            for col in _ID_COLUMNS.intersection(df.columns):
                df[col] = df[col].map(lambda v: v if pd.isna(v) else str(v))
            tables[name] = df
    return tables


def _tables_from_directory(feed, names: list[str]) -> dict[str, pd.DataFrame]:
    tables = {}
    for name in names:
        path = os.path.join(feed, f"{name}.txt")
        if os.path.exists(path):
            tables[name] = _read_csv(path)
    return tables


def _tables_from_zip(feed, names: list[str]) -> dict[str, pd.DataFrame]:
    tables = {}
    with zipfile.ZipFile(feed) as archive:
        # the files may be in a subdirectory of the archive
        members = {os.path.basename(m): m for m in archive.namelist()}
        for name in names:
            member = members.get(f"{name}.txt")
            if member is not None:
                with archive.open(member) as f:
                    tables[name] = _read_csv(io.TextIOWrapper(f, "utf-8-sig"))
    return tables


def _read_feed(feed, names: list[str], required: set[str]) -> dict[str, pd.DataFrame]:
    """Read the tables `names` of a GTFS feed: a zip file, a directory, or a
    mapping of table names to DataFrames. The identifiers are read as strings.
    The tables that are not in `required` may be missing."""
    is_path = isinstance(feed, (str, os.PathLike))
    if isinstance(feed, dict):
        tables = _tables_from_dict(feed, names)
    elif is_path and os.path.isdir(feed):
        tables = _tables_from_directory(feed, names)
    elif is_path and zipfile.is_zipfile(feed):
        tables = _tables_from_zip(feed, names)
    else:
        raise ValueError(
            "the feed should be a GTFS zip file, a directory holding the GTFS "
            f"files, or a dict of DataFrames, got {feed!r}"
        )
    missing = sorted(required - set(tables))
    if missing:
        raise ValueError(f"the GTFS feed has no {', '.join(missing)} table")
    return tables


def _seconds(values: pd.Series, name: str) -> np.ndarray:
    """GTFS times 'H:MM:SS' (possibly after 24:00:00) as seconds since noon
    minus 12 hours, i.e. since the start of the service day. NaN if empty."""
    text = values.astype("string").str.strip()
    parts = text.str.split(":", expand=True)
    if parts.shape[1] != 3:
        if text.isna().all():
            return np.full(len(values), np.nan)
        raise ValueError(f"the {name} should be times in the H:MM:SS format")
    numbers = parts.apply(pd.to_numeric, errors="coerce")
    bad = numbers.isna().any(axis=1) & text.notna()
    if bad.any():
        example = text[bad].iloc[0]
        raise ValueError(f"the {name} should be in the H:MM:SS format, got {example!r}")
    return (numbers[0] * 3600.0 + numbers[1] * 60.0 + numbers[2]).to_numpy(np.float64)


def _time(value, name: str) -> float:
    """A time of day given as 'HH:MM[:SS]', a datetime.time, or seconds."""
    if isinstance(value, _dt.time):
        return value.hour * 3600.0 + value.minute * 60.0 + value.second
    if isinstance(value, str):
        parts = value.strip().split(":")
        if len(parts) == 2:
            parts.append("0")
        try:
            h, m, s = (float(p) for p in parts)
        except ValueError:
            raise ValueError(
                f"{name} should be a time 'HH:MM:SS', got {value!r}"
            ) from None
        return h * 3600.0 + m * 60.0 + s
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    ):
        return float(value)
    raise TypeError(f"{name} should be a time 'HH:MM:SS' or seconds, got {value!r}")


def _date(value) -> _dt.date:
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    if isinstance(value, str):
        text = value.strip().replace("-", "")
        try:
            return _dt.datetime.strptime(text, "%Y%m%d").date()
        except ValueError:
            pass
    raise ValueError(
        f"the date should be 'YYYY-MM-DD' or a datetime.date, got {value!r}"
    )


def _active_services(tables: dict[str, pd.DataFrame], date: _dt.date) -> set[str]:
    """The service_id of the services running on `date`, from calendar and
    calendar_dates (both optional, but at least one is needed)."""
    if "calendar" not in tables and "calendar_dates" not in tables:
        raise ValueError(
            "the GTFS feed has neither a calendar nor a calendar_dates table"
        )
    day = int(date.strftime("%Y%m%d"))
    services: set[str] = set()
    if "calendar" in tables:
        cal = tables["calendar"]
        weekday = date.strftime("%A").lower()
        if weekday not in cal.columns:
            raise ValueError(f"the calendar table has no {weekday} column")
        start = pd.to_numeric(cal["start_date"], errors="coerce")
        end = pd.to_numeric(cal["end_date"], errors="coerce")
        running = (
            (cal[weekday].astype(str).str.strip() == "1")
            & (start <= day)
            & (end >= day)
        )
        services |= set(cal.loc[running, "service_id"])
    if "calendar_dates" in tables:
        exc = tables["calendar_dates"]
        today = exc[pd.to_numeric(exc["date"], errors="coerce") == day]
        kind = today["exception_type"].astype(str).str.strip()
        services |= set(today.loc[kind == "1", "service_id"])
        services -= set(today.loc[kind == "2", "service_id"])
    return services


# geometry ------------------------------------------------------------------ #


def _haversine(lon1, lat1, lon2, lat2) -> np.ndarray:
    lon1, lat1, lon2, lat2 = (
        np.radians(np.asarray(a, dtype=np.float64)) for a in (lon1, lat1, lon2, lat2)
    )
    a = (
        np.sin((lat2 - lat1) / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    )
    return 2.0 * _EARTH_RADIUS * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _pairs_within(
    lon1: np.ndarray,
    lat1: np.ndarray,
    lon2: np.ndarray,
    lat2: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs (i, j) of points of the two sets closer than `radius` meters,
    with their distance: the points are binned in a grid of cells of the size
    of the radius, and only the neighbouring cells are compared."""
    empty = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0))
    if radius <= 0.0 or len(lon1) == 0 or len(lon2) == 0:
        return empty
    # local equirectangular projection, in meters
    lat0 = np.radians(np.mean(np.concatenate([lat1, lat2])))
    scale = np.radians(1.0) * _EARTH_RADIUS

    def cells(lon, lat):
        x = np.floor(lon * scale * np.cos(lat0) / radius).astype(np.int64)
        y = np.floor(lat * scale / radius).astype(np.int64)
        return x, y

    x1, y1 = cells(lon1, lat1)
    x2, y2 = cells(lon2, lat2)
    right = pd.DataFrame({"j": np.arange(len(lon2)), "x": x2, "y": y2})
    found_i, found_j = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            left = pd.DataFrame({"i": np.arange(len(lon1)), "x": x1 + dx, "y": y1 + dy})
            m = left.merge(right, on=["x", "y"])
            found_i.append(m["i"].to_numpy())
            found_j.append(m["j"].to_numpy())
    i = np.concatenate(found_i)
    j = np.concatenate(found_j)
    distance = _haversine(lon1[i], lat1[i], lon2[j], lat2[j])
    keep = distance <= radius
    return i[keep], j[keep], distance[keep]


# network ------------------------------------------------------------------- #


@dataclass
class TransitNetwork:
    """A transit network built from a GTFS feed by `from_gtfs`.

    Attributes
    ----------
    edges : pandas.DataFrame
        One row per edge, with the columns 'tail', 'head', 'trav_time'
        (seconds) and 'freq' (vehicles per second, infinite when there is no
        waiting) expected by `HyperpathGenerating`, and the columns 'kind'
        ('boarding', 'ride', 'dwell', 'alighting', 'walk' or 'connector'),
        'line_id', 'from_stop_id' and 'to_stop_id'.
    stops : pandas.DataFrame
        The stops served in the period: 'stop_id', 'stop_name', 'stop_lon',
        'stop_lat' and 'vertex'.
    lines : pandas.DataFrame
        The lines: 'line_id', 'route_id', 'direction_id', 'route_short_name',
        'route_type', 'n_stops', 'n_trips' (departures in the period), 'freq'
        (per second) and 'headway' (seconds).
    zones : pandas.DataFrame or None
        The zones given to `from_gtfs`, with their 'origin_vertex',
        'destination_vertex' and the number of stops they are connected to,
        'n_stops'.
    vertex_count : int
        Number of vertices.
    """

    edges: pd.DataFrame
    stops: pd.DataFrame
    lines: pd.DataFrame
    zones: pd.DataFrame | None
    vertex_count: int
    _stop_vertex: dict = field(default_factory=dict, repr=False)
    _zone_origin: dict = field(default_factory=dict, repr=False)
    _zone_destination: dict = field(default_factory=dict, repr=False)

    def __repr__(self) -> str:
        n_zones = 0 if self.zones is None else len(self.zones)
        return (
            f"TransitNetwork(n_stops={len(self.stops)}, n_lines={len(self.lines)}, "
            f"n_zones={n_zones}, vertex_count={self.vertex_count}, "
            f"n_edges={len(self.edges)})"
        )

    def stop_vertex(self, stop_id) -> int:
        """The vertex of a stop, from its GTFS stop_id."""
        try:
            return self._stop_vertex[str(stop_id)]
        except KeyError:
            raise KeyError(f"stop {stop_id!r} is not in the network") from None

    def zone_origin(self, zone_id) -> int:
        """The origin vertex of a zone given to `from_gtfs`: the trips from
        the zone start there."""
        try:
            return self._zone_origin[zone_id]
        except KeyError:
            raise KeyError(f"zone {zone_id!r} is not in the network") from None

    def zone_destination(self, zone_id) -> int:
        """The destination vertex of a zone given to `from_gtfs`: the trips to
        the zone end there."""
        try:
            return self._zone_destination[zone_id]
        except KeyError:
            raise KeyError(f"zone {zone_id!r} is not in the network") from None

    def assign(
        self,
        demand: pd.DataFrame,
        origin: str = "origin",
        destination: str = "destination",
        volume: str = "volume",
        by: str | None = None,
    ) -> pd.DataFrame:
        """Assign a demand with the Spiess & Florian algorithm.

        The optimal strategies are computed for each destination, and the
        demand of every origin is loaded on the edges.

        Parameters
        ----------
        demand : pandas.DataFrame
            One row per origin-destination pair, with the demand.
        origin, destination, volume : str, optional
            Names of the columns of `demand`.
        by : {'zone', 'stop'}, optional (default=None)
            Whether the origins and destinations are zone or stop identifiers.
            By default, zones if the network has zones, stops otherwise.

        Returns
        -------
        pandas.DataFrame
            The edges, with the assigned volume in the 'volume' column.
        """
        from edsger.commons import DTYPE_INF_PY
        from edsger.transit import HyperpathGenerating

        if by is None:
            by = "zone" if self.zones is not None else "stop"
        if by == "zone":
            if self.zones is None:
                raise ValueError("the network has no zones: use by='stop'")
            from_vertex, to_vertex = self.zone_origin, self.zone_destination
        elif by == "stop":
            from_vertex = to_vertex = self.stop_vertex
        else:
            raise ValueError(f"argument 'by' should be 'zone' or 'stop', got {by!r}")
        for col in (origin, destination, volume):
            if col not in demand.columns:
                raise KeyError(f"the demand has no column {col!r}")

        # the trips within a zone or from a stop to itself are not assigned
        demand = demand[
            (demand[origin] != demand[destination]) & (demand[volume] > 0.0)
        ]
        od = pd.DataFrame(
            {
                "o": [from_vertex(v) for v in demand[origin]],
                "d": [to_vertex(v) for v in demand[destination]],
                "v": np.asarray(demand[volume], dtype=np.float64),
            }
        )
        total = np.zeros(len(self.edges))
        unassigned = 0.0
        hp = HyperpathGenerating(self.edges[["tail", "head", "trav_time", "freq"]])
        for d, group in od.groupby("d", sort=True):
            group = group.groupby("o", as_index=False)["v"].sum()
            hp.run(
                origin=group["o"].tolist(),
                destination=int(np.asarray(d)),
                volume=group["v"].tolist(),
            )
            total += hp.edges["volume"].to_numpy()
            # the unreachable vertices keep the largest float as travel time
            u_i = np.asarray(hp.u_i_vec)[group["o"].to_numpy()]
            unassigned += group.loc[u_i >= DTYPE_INF_PY, "v"].sum()
        if unassigned > 0.0:
            warnings.warn(
                f"a demand of {unassigned:g} could not be assigned: there is no "
                "path from its origin to its destination",
                stacklevel=2,
            )
        return self.edges.assign(volume=total)


def from_gtfs(
    feed: Any,
    date,
    start,
    end,
    *,
    zones: pd.DataFrame | None = None,
    max_walk_distance: float = 200.0,
    max_connector_distance: float = 500.0,
    walk_speed: float = 1.0,
    waiting_factor: float = 0.5,
    route_types: list[int] | None = None,
) -> TransitNetwork:
    """Build a frequency-based transit network from a GTFS feed.

    The trips running on `date` and leaving their first stop between `start`
    and `end` are grouped into lines: the trips of a route and direction with
    the same sequence of stops. The frequency of a line is its number of
    departures divided by the duration of the period, and the travel and dwell
    times are the means over its trips. Trips defined by headways
    (frequencies.txt) count once per departure in the period.

    Parameters
    ----------
    feed : str, os.PathLike or dict
        A GTFS zip file, a directory holding the GTFS text files, or a dict
        mapping the table names ('stops', 'routes', 'trips', 'stop_times',
        'calendar', 'calendar_dates', 'frequencies') to DataFrames.
    date : str or datetime.date
        The day of service, 'YYYY-MM-DD'.
    start, end : str, datetime.time or float
        The period, as times 'HH:MM:SS' (after 24:00:00 for the trips of the
        service day running after midnight) or seconds.
    zones : pandas.DataFrame, optional (default=None)
        Origins and destinations of the demand, with the columns 'zone_id',
        'lon' and 'lat' (degrees). Each zone is a vertex, connected in both
        directions to the stops within `max_connector_distance`, or to its
        nearest stop if there is none.
    max_walk_distance : float, optional (default=200.0)
        Walking edges join the stops closer than this distance, in meters
        (great-circle distance). 0 for no walking edges.
    max_connector_distance : float, optional (default=500.0)
        Largest distance between a zone and the stops it is connected to, in
        meters.
    walk_speed : float, optional (default=1.0)
        Walking speed in meters per second, applied to the great-circle
        distances: the default, lower than a usual walking speed, accounts
        for the detours of the street network.
    waiting_factor : float, optional (default=0.5)
        The expected waiting time at a stop is `waiting_factor` times the
        combined headway of the attractive lines (the inverse of the sum of
        their frequencies). 0.5, half the headway, corresponds to regular
        headways and travellers arriving at random, as in the example of
        Spiess and Florian; 1.0 to exponentially distributed headways. The
        boarding edges carry the frequency of the line divided by this factor,
        since `HyperpathGenerating` counts a waiting time of 1 / freq.
    route_types : list of int, optional (default=None)
        Keep the routes of these GTFS route types only (e.g. 3 for buses).

    Returns
    -------
    TransitNetwork
        The network: `edges` is ready for `HyperpathGenerating`, and
        `assign` loads a demand matrix on it.

    Examples
    --------
    >>> import pandas as pd
    >>> from edsger.gtfs import from_gtfs
    >>> from edsger.networks import create_sf_gtfs
    >>> net = from_gtfs(create_sf_gtfs(), "2026-01-05", "07:00", "09:00")
    >>> net
    TransitNetwork(n_stops=4, n_lines=4, n_zones=0, vertex_count=16, n_edges=20)
    >>> demand = pd.DataFrame({"origin": ["A"], "destination": ["B"], "volume": [100.0]})
    >>> loaded = net.assign(demand)
    >>> rides = loaded[loaded["kind"] == "ride"]
    >>> rides.groupby("line_id")["volume"].max().round(2).to_dict()
    {'1:0:0': 50.0, '2:0:0': 50.0, '3:0:0': 8.33, '4:0:0': 41.67}
    """
    start_s, end_s = _time(start, "start"), _time(end, "end")
    if not end_s > start_s:
        raise ValueError("the end of the period should be after its start")
    day = _date(date)
    _check_parameters(
        max_walk_distance, max_connector_distance, walk_speed, waiting_factor
    )
    tables = _read_feed(feed, _TABLES, _REQUIRED_TABLES)

    trips, routes = _trips_of_the_day(tables, day, route_types)
    st = _stop_times(tables["stop_times"], trips)
    trips = _departures(tables, trips, st, start_s, end_s)
    if trips.empty:
        raise ValueError(
            f"no trip of the feed leaves its first stop between {start!r} and "
            f"{end!r} on {day.isoformat()}"
        )
    st = st[st["trip_id"].isin(trips["trip_id"])]
    trips, st = _group_lines(trips, st)
    seg = _segments(st)
    lines = _lines(trips, routes, seg, end_s - start_s)
    stops = _stops(tables["stops"], seg)

    builder = _EdgeBuilder(stops)
    builder.add_lines(seg, lines, waiting_factor)
    if max_walk_distance > 0.0:
        builder.add_walking(max_walk_distance, walk_speed)
    zone_table = None
    if zones is not None:
        zone_table = builder.add_zones(zones, max_connector_distance, walk_speed)

    return TransitNetwork(
        edges=builder.edges(),
        stops=stops,
        lines=lines,
        zones=zone_table,
        vertex_count=builder.vertex_count,
        _stop_vertex=builder.stop_vertex,
        _zone_origin=builder.zone_origin,
        _zone_destination=builder.zone_destination,
    )


def _check_parameters(
    max_walk_distance, max_connector_distance, walk_speed, waiting_factor
) -> None:
    for name, value in (
        ("max_walk_distance", max_walk_distance),
        ("max_connector_distance", max_connector_distance),
    ):
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} should be a nonnegative distance, got {value!r}")
    for name, value in (("walk_speed", walk_speed), ("waiting_factor", waiting_factor)):
        if not (np.isfinite(value) and value > 0.0):
            raise ValueError(f"{name} should be positive, got {value!r}")


def _trips_of_the_day(
    tables: dict[str, pd.DataFrame], day: _dt.date, route_types
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The trips running on `day`, of the selected route types, and the routes."""
    services = _active_services(tables, day)
    trips = tables["trips"]
    trips = trips[trips["service_id"].isin(services)]
    routes = tables["routes"]
    if route_types is not None:
        types = pd.to_numeric(routes["route_type"], errors="coerce")
        routes = routes[types.isin([int(t) for t in route_types])]
        trips = trips[trips["route_id"].isin(routes["route_id"])]
    trips = trips.copy()
    if "direction_id" not in trips.columns:
        trips["direction_id"] = "0"
    trips["direction_id"] = trips["direction_id"].fillna("0")
    return trips, routes


def _stop_times(stop_times: pd.DataFrame, trips: pd.DataFrame) -> pd.DataFrame:
    """The stop times of the trips, in seconds, with the position of each stop
    in its trip ('pos'). Only the timepoints may have times: the others are
    interpolated linearly along the stop sequence."""
    st = stop_times[stop_times["trip_id"].isin(trips["trip_id"])].copy()
    st["seq"] = pd.to_numeric(st["stop_sequence"], errors="raise")
    st["arr"] = _seconds(st["arrival_time"], "arrival times")
    st["dep"] = _seconds(st["departure_time"], "departure times")
    st = st.sort_values(["trip_id", "seq"], kind="stable").reset_index(drop=True)
    st["arr"] = st["arr"].fillna(st["dep"])
    st["dep"] = st["dep"].fillna(st["arr"])
    if st["arr"].isna().any():
        st[["arr", "dep"]] = st.groupby("trip_id", sort=False)[
            ["arr", "dep"]
        ].transform(lambda s: s.interpolate(limit_area="inside"))
        incomplete = st.loc[st["arr"].isna(), "trip_id"].unique()
        st = st[~st["trip_id"].isin(incomplete)]
    st["pos"] = st.groupby("trip_id", sort=False).cumcount()
    return st


def _departures(
    tables: dict[str, pd.DataFrame],
    trips: pd.DataFrame,
    st: pd.DataFrame,
    start_s: float,
    end_s: float,
) -> pd.DataFrame:
    """The trips with at least one departure in [start_s, end_s), with their
    number of departures 'n_dep': 1 for a scheduled trip, the number of
    headways in the period for a trip of frequencies.txt."""
    first = st[st["pos"] == 0].set_index("trip_id")["dep"]
    departures = ((first >= start_s) & (first < end_s)).astype(np.float64)
    fr = tables.get("frequencies")
    if fr is not None and len(fr) > 0:
        fr = fr[fr["trip_id"].isin(first.index)]
        f_start = _seconds(fr["start_time"], "frequencies start times")
        f_end = _seconds(fr["end_time"], "frequencies end times")
        headway = pd.to_numeric(fr["headway_secs"], errors="raise").to_numpy(np.float64)
        # departures f_start + k * headway < f_end that are in [start_s, end_s)
        lo = np.maximum(f_start, start_s)
        hi = np.minimum(f_end, end_s)
        count = np.ceil((hi - f_start) / headway) - np.ceil((lo - f_start) / headway)
        count = np.where(hi > lo, np.maximum(count, 0.0), 0.0)
        per_trip = pd.Series(count, index=fr["trip_id"].to_numpy())
        per_trip = per_trip.groupby(level=0).sum()
        # a trip of frequencies.txt runs at its headways, not at its own times
        departures.loc[departures.index.isin(per_trip.index)] = 0.0
        departures = departures.add(per_trip, fill_value=0.0)
    departures = departures[departures > 0.0]
    trips = trips[trips["trip_id"].isin(departures.index)].copy()
    trips["n_dep"] = departures.reindex(trips["trip_id"]).to_numpy()
    return trips


def _group_lines(
    trips: pd.DataFrame, st: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A line per route, direction and sequence of stops, with the identifier
    'route_id:direction_id:n'. The line_id and n_dep columns are added to the
    trips and the stop times."""
    pattern = st.groupby("trip_id", sort=False)["stop_id"].agg(tuple)
    trips = trips.assign(pattern=trips["trip_id"].map(pattern))
    trips = trips[trips["pattern"].map(len) >= 2]
    keys = trips[["route_id", "direction_id", "pattern"]].drop_duplicates()
    keys = keys.sort_values(["route_id", "direction_id"], kind="stable")
    keys = keys.reset_index(drop=True)
    n = keys.groupby(["route_id", "direction_id"]).cumcount()
    keys["line_id"] = (
        keys["route_id"].astype(str)
        + ":"
        + keys["direction_id"].astype(str)
        + ":"
        + n.astype(str)
    )
    trips = trips.merge(keys, on=["route_id", "direction_id", "pattern"])
    st = st.merge(trips[["trip_id", "line_id", "n_dep"]], on="trip_id")
    return trips, st


def _segments(st: pd.DataFrame) -> pd.DataFrame:
    """One row per line and stop position, with the stop, the mean running
    time to the next stop ('run') and the mean dwell time ('dwell'), weighted
    by the departures."""
    st = st.sort_values(["trip_id", "pos"], kind="stable")
    next_arr = st.groupby("trip_id", sort=False)["arr"].shift(-1)
    st = st.assign(
        w_run=(next_arr - st["dep"]).clip(lower=0.0) * st["n_dep"],
        w_dwell=(st["dep"] - st["arr"]).clip(lower=0.0) * st["n_dep"],
    )
    seg = (
        st.groupby(["line_id", "pos"], sort=True)
        .agg(
            stop_id=("stop_id", "first"),
            w=("n_dep", "sum"),
            w_run=("w_run", "sum"),
            w_dwell=("w_dwell", "sum"),
        )
        .reset_index()
    )
    seg["run"] = seg["w_run"] / seg["w"]
    seg["dwell"] = seg["w_dwell"] / seg["w"]
    seg["n_stops"] = seg.groupby("line_id")["pos"].transform("size")
    return seg.drop(columns=["w", "w_run", "w_dwell"])


def _lines(
    trips: pd.DataFrame, routes: pd.DataFrame, seg: pd.DataFrame, period: float
) -> pd.DataFrame:
    lines = (
        trips.groupby("line_id", sort=True)
        .agg(
            route_id=("route_id", "first"),
            direction_id=("direction_id", "first"),
            n_trips=("n_dep", "sum"),
        )
        .reset_index()
    )
    lines["n_trips"] = lines["n_trips"].round().astype(np.int64)
    lines["freq"] = lines["n_trips"] / period
    lines["headway"] = period / lines["n_trips"]
    info = routes.drop_duplicates("route_id").set_index("route_id")
    for col in ("route_short_name", "route_type"):
        lines[col] = lines["route_id"].map(info[col]) if col in info.columns else pd.NA
    lines["route_type"] = pd.to_numeric(lines["route_type"], errors="coerce")
    lines["route_type"] = lines["route_type"].astype("Int64")
    lines["n_stops"] = lines["line_id"].map(seg.groupby("line_id")["pos"].size())
    return lines[_LINE_COLUMNS].reset_index(drop=True)


def _stops(stops_table: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """The stops served by the lines, with their vertex index."""
    stops = pd.DataFrame({"stop_id": pd.unique(seg["stop_id"])})
    info = stops_table.drop_duplicates("stop_id").set_index("stop_id")
    for col in ("stop_name", "stop_lon", "stop_lat"):
        stops[col] = stops["stop_id"].map(info[col]) if col in info.columns else pd.NA
    stops["stop_lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")
    stops["stop_lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
    stops["vertex"] = np.arange(len(stops), dtype=np.int64)
    return stops


def _edge_frame(tail, head, trav_time, freq, kind, line_id, from_id, to_id):
    return pd.DataFrame(
        {
            "tail": tail,
            "head": head,
            "trav_time": trav_time,
            "freq": freq,
            "kind": kind,
            "line_id": line_id,
            "from_stop_id": from_id,
            "to_stop_id": to_id,
        }
    )


class _EdgeBuilder:
    """Numbers the vertices and collects the edges of the network: the stop
    vertices first, then the departure and arrival vertices of the lines,
    then the zones."""

    def __init__(self, stops: pd.DataFrame) -> None:
        self.stops = stops
        self.located = stops.dropna(subset=["stop_lon", "stop_lat"])
        self.stop_vertex = dict(zip(stops["stop_id"], stops["vertex"], strict=True))
        self.zone_origin: dict = {}
        self.zone_destination: dict = {}
        self.vertex_count = len(stops)
        self.parts: list[pd.DataFrame] = []

    def _new_vertices(self, count: int) -> np.ndarray:
        vertices = self.vertex_count + np.arange(count, dtype=np.int64)
        self.vertex_count += count
        return vertices

    def add_lines(
        self, seg: pd.DataFrame, lines: pd.DataFrame, waiting_factor: float
    ) -> None:
        """Boarding, ride, dwell and alighting edges. Each line has a departure
        vertex at its stops 0 .. n-2 and an arrival vertex at its stops
        1 .. n-1."""
        seg = seg.merge(lines[["line_id", "freq"]], on="line_id")
        seg["v_stop"] = seg["stop_id"].map(self.stop_vertex).astype(np.int64)
        is_dep = (seg["pos"] < seg["n_stops"] - 1).to_numpy()
        is_arr = (seg["pos"] > 0).to_numpy()
        seg["v_dep"] = -1
        seg.loc[is_dep, "v_dep"] = self._new_vertices(int(is_dep.sum()))
        seg["v_arr"] = -1
        seg.loc[is_arr, "v_arr"] = self._new_vertices(int(is_arr.sum()))
        seg["next_stop_id"] = seg.groupby("line_id")["stop_id"].shift(-1)
        seg["next_v_arr"] = seg.groupby("line_id")["v_arr"].shift(-1)

        dep, mid, arr = seg[is_dep], seg[is_dep & is_arr], seg[is_arr]
        self.parts += [
            _edge_frame(
                dep["v_stop"],
                dep["v_dep"],
                0.0,
                dep["freq"] / waiting_factor,
                "boarding",
                dep["line_id"],
                dep["stop_id"],
                dep["stop_id"],
            ),
            _edge_frame(
                dep["v_dep"],
                dep["next_v_arr"].astype(np.int64),
                dep["run"],
                np.inf,
                "ride",
                dep["line_id"],
                dep["stop_id"],
                dep["next_stop_id"],
            ),
            _edge_frame(
                mid["v_arr"],
                mid["v_dep"],
                mid["dwell"],
                np.inf,
                "dwell",
                mid["line_id"],
                mid["stop_id"],
                mid["stop_id"],
            ),
            _edge_frame(
                arr["v_arr"],
                arr["v_stop"],
                0.0,
                np.inf,
                "alighting",
                arr["line_id"],
                arr["stop_id"],
                arr["stop_id"],
            ),
        ]

    def add_walking(self, max_distance: float, walk_speed: float) -> None:
        """Walking edges between the stops closer than max_distance."""
        missing = len(self.stops) - len(self.located)
        if missing:
            warnings.warn(
                f"{missing} stops have no coordinates: no walking edges from or "
                "to them",
                stacklevel=3,
            )
        lon = self.located["stop_lon"].to_numpy()
        lat = self.located["stop_lat"].to_numpy()
        i, j, dist = _pairs_within(lon, lat, lon, lat, max_distance)
        keep = i != j
        i, j, dist = i[keep], j[keep], dist[keep]
        vertex = self.located["vertex"].to_numpy()
        stop_id = self.located["stop_id"].to_numpy()
        self.parts.append(
            _edge_frame(
                vertex[i],
                vertex[j],
                dist / walk_speed,
                np.inf,
                "walk",
                pd.NA,
                stop_id[i],
                stop_id[j],
            )
        )

    def add_zones(
        self, zones: pd.DataFrame, max_distance: float, walk_speed: float
    ) -> pd.DataFrame:
        """Zones, connected to the stops within max_distance, or to their
        nearest stop: edges from the origin vertex of the zone to the stops,
        and from the stops to its destination vertex."""
        for col in ("zone_id", "lon", "lat"):
            if col not in zones.columns:
                raise KeyError(f"the zones have no column {col!r}")
        if zones["zone_id"].duplicated().any():
            raise ValueError("the zone identifiers should be unique")
        if self.located.empty:
            raise ValueError(
                "the stops have no coordinates: the zones cannot be connected"
            )
        table = zones[["zone_id", "lon", "lat"]].reset_index(drop=True).copy()
        table["origin_vertex"] = self._new_vertices(len(table))
        table["destination_vertex"] = self._new_vertices(len(table))
        self.zone_origin = dict(
            zip(table["zone_id"], table["origin_vertex"], strict=True)
        )
        self.zone_destination = dict(
            zip(table["zone_id"], table["destination_vertex"], strict=True)
        )
        zlon = table["lon"].to_numpy(np.float64)
        zlat = table["lat"].to_numpy(np.float64)
        slon = self.located["stop_lon"].to_numpy()
        slat = self.located["stop_lat"].to_numpy()
        zi, sj, dist = _pairs_within(zlon, zlat, slon, slat, max_distance)
        lonely = np.setdiff1d(np.arange(len(table)), zi)
        if len(lonely):
            nearest = np.array(
                [np.argmin(_haversine(zlon[z], zlat[z], slon, slat)) for z in lonely]
            )
            far = _haversine(zlon[lonely], zlat[lonely], slon[nearest], slat[nearest])
            zi = np.concatenate([zi, lonely])
            sj = np.concatenate([sj, nearest])
            dist = np.concatenate([dist, far])
        table["n_stops"] = np.bincount(zi, minlength=len(table))
        z_origin = table["origin_vertex"].to_numpy()[zi]
        z_destination = table["destination_vertex"].to_numpy()[zi]
        s_vertex = self.located["vertex"].to_numpy()[sj]
        s_id = self.located["stop_id"].to_numpy()[sj]
        walk = dist / walk_speed
        self.parts += [
            _edge_frame(
                z_origin, s_vertex, walk, np.inf, "connector", pd.NA, pd.NA, s_id
            ),
            _edge_frame(
                s_vertex, z_destination, walk, np.inf, "connector", pd.NA, s_id, pd.NA
            ),
        ]
        return table

    def edges(self) -> pd.DataFrame:
        edges = pd.concat(self.parts, ignore_index=True)[_EDGE_COLUMNS]
        edges["tail"] = edges["tail"].astype(np.int64)
        edges["head"] = edges["head"].astype(np.int64)
        edges["trav_time"] = edges["trav_time"].astype(np.float64)
        edges["freq"] = edges["freq"].astype(np.float64)
        for col in ("kind", "line_id", "from_stop_id", "to_stop_id"):
            edges[col] = edges[col].astype("string")
        return edges
