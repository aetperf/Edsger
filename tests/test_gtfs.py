"""Transit networks built from GTFS feeds (edsger.gtfs)."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from edsger import HyperpathGenerating
from edsger.gtfs import TransitNetwork, from_gtfs
from edsger.networks import create_sf_gtfs

DATE = "2026-01-05"  # a Monday


def sf_network(**kwargs) -> TransitNetwork:
    return from_gtfs(create_sf_gtfs(), DATE, "07:00", "09:00", **kwargs)


def expected_times(net: TransitNetwork, destination: str = "B") -> dict:
    hp = HyperpathGenerating(net.edges)
    hp.run(
        origin=net.stop_vertex("A"),
        destination=net.stop_vertex(destination),
        volume=1.0,
    )
    return {s: hp.u_i_vec[net.stop_vertex(s)] / 60.0 for s in ("A", "X", "Y", "B")}


def write_feed(tables: dict, directory) -> None:
    directory.mkdir(exist_ok=True)
    for name, df in tables.items():
        df.to_csv(directory / f"{name}.txt", index=False)


# the network of Spiess and Florian ----------------------------------------- #


def test_sf_network_structure():
    net = sf_network()
    assert len(net.stops) == 4 and len(net.lines) == 4
    assert net.lines.set_index("route_id")["n_trips"].to_dict() == {
        "1": 10,
        "2": 10,
        "3": 4,
        "4": 20,  # frequencies.txt: one trip every 6 minutes
    }
    assert np.allclose(net.lines["headway"], [720.0, 720.0, 1800.0, 360.0])
    kinds = net.edges["kind"].value_counts().to_dict()
    assert kinds == {"boarding": 6, "ride": 6, "alighting": 6, "dwell": 2}
    assert net.edges["tail"].max() < net.vertex_count
    assert net.edges["head"].max() < net.vertex_count
    # far apart stops: no walking edges
    assert "walk" not in kinds


def test_sf_network_times_of_the_paper():
    times = expected_times(sf_network())
    assert times["A"] == pytest.approx(27.75)
    assert times["X"] == pytest.approx(19.0714, abs=1e-4)
    assert times["Y"] == pytest.approx(11.5)


def test_waiting_factor():
    # waiting the full combined headway: 3 more minutes at A and 2.5 at Y
    times = expected_times(sf_network(waiting_factor=1.0))
    assert times["Y"] == pytest.approx(14.0)
    assert times["A"] == pytest.approx(32.0)


def test_sf_network_volumes_of_the_paper():
    net = sf_network()
    res = net.assign(
        pd.DataFrame({"origin": ["A"], "destination": ["B"], "volume": [1.0]})
    )
    rides = res[res["kind"] == "ride"].set_index(["line_id", "from_stop_id"])["volume"]
    assert rides.to_dict() == pytest.approx(
        {
            ("1:0:0", "A"): 0.5,
            ("2:0:0", "A"): 0.5,
            ("2:0:0", "X"): 0.5,
            ("3:0:0", "X"): 0.0,
            ("3:0:0", "Y"): 1.0 / 12.0,
            ("4:0:0", "Y"): 5.0 / 12.0,
        }
    )
    # the whole demand reaches the destination
    into_b = res[(res["head"] == net.stop_vertex("B"))]["volume"].sum()
    assert into_b == pytest.approx(1.0)


def test_hyperpath_keeps_the_edge_order():
    net = sf_network()
    hp = HyperpathGenerating(net.edges)
    assert np.array_equal(hp.edges["tail"], net.edges["tail"])
    assert np.array_equal(hp.edges["head"], net.edges["head"])


# feed formats -------------------------------------------------------------- #


def test_feed_directory_and_zip(tmp_path):
    tables = create_sf_gtfs()
    write_feed(tables, tmp_path / "feed")
    from_dir = from_gtfs(tmp_path / "feed", DATE, "07:00", "09:00")
    archive = tmp_path / "feed.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in tables:
            # in a subdirectory of the archive, which some feeds do
            z.write(tmp_path / "feed" / f"{name}.txt", f"gtfs/{name}.txt")
    from_zip = from_gtfs(str(archive), DATE, "07:00", "09:00")
    reference = sf_network()
    for net in (from_dir, from_zip):
        pd.testing.assert_frame_equal(net.edges, reference.edges)
        pd.testing.assert_frame_equal(net.lines, reference.lines, check_dtype=False)


def test_invalid_feed():
    with pytest.raises(ValueError, match="GTFS zip file"):
        from_gtfs(42, DATE, "07:00", "09:00")
    tables = create_sf_gtfs()
    del tables["stop_times"]
    with pytest.raises(ValueError, match="stop_times"):
        from_gtfs(tables, DATE, "07:00", "09:00")
    tables = create_sf_gtfs()
    del tables["calendar"]
    with pytest.raises(ValueError, match="calendar"):
        from_gtfs(tables, DATE, "07:00", "09:00")


# service day and period ---------------------------------------------------- #


def test_no_service_on_the_date():
    with pytest.raises(ValueError, match="no trip"):
        from_gtfs(create_sf_gtfs(), "2026-01-03", "07:00", "09:00")  # a Saturday


def test_calendar_dates_exceptions():
    tables = create_sf_gtfs()
    tables["calendar_dates"] = pd.DataFrame(
        {"service_id": ["weekday"], "date": ["20260105"], "exception_type": [2]}
    )
    with pytest.raises(ValueError, match="no trip"):
        from_gtfs(tables, DATE, "07:00", "09:00")
    # a service added on a Saturday
    tables["calendar_dates"] = pd.DataFrame(
        {"service_id": ["weekday"], "date": ["20260103"], "exception_type": [1]}
    )
    assert len(from_gtfs(tables, "2026-01-03", "07:00", "09:00").lines) == 4
    # calendar_dates alone
    del tables["calendar"]
    assert len(from_gtfs(tables, "2026-01-03", "07:00", "09:00").lines) == 4


def test_period_and_frequencies():
    # 08:00 - 09:00: half of the departures
    net = from_gtfs(create_sf_gtfs(), DATE, "08:00", "09:00")
    assert net.lines.set_index("route_id")["n_trips"].to_dict() == {
        "1": 5,
        "2": 5,
        "3": 2,
        "4": 10,
    }
    # a period overlapping the end of the headway-based service
    net = from_gtfs(create_sf_gtfs(), DATE, "08:30", "10:00")
    assert net.lines.set_index("route_id")["n_trips"]["4"] == 5
    assert net.lines.set_index("route_id")["headway"]["4"] == pytest.approx(1080.0)


def test_times_after_midnight():
    tables = create_sf_gtfs()
    shift = pd.Timedelta(hours=18)

    def later(clock: str) -> str:
        t = pd.Timedelta(clock) + shift
        s = int(t.total_seconds())
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"

    for col in ("arrival_time", "departure_time"):
        tables["stop_times"][col] = tables["stop_times"][col].map(later)
    for col in ("start_time", "end_time"):
        tables["frequencies"][col] = tables["frequencies"][col].map(later)
    net = from_gtfs(tables, DATE, "25:00:00", "27:00:00")
    assert expected_times(net)["A"] == pytest.approx(27.75)


def test_times_arguments():
    a = from_gtfs(create_sf_gtfs(), DATE, 7 * 3600, 9 * 3600)
    import datetime

    b = from_gtfs(
        create_sf_gtfs(), datetime.date(2026, 1, 5), datetime.time(7), datetime.time(9)
    )
    pd.testing.assert_frame_equal(a.edges, b.edges)
    with pytest.raises(ValueError, match="after its start"):
        from_gtfs(create_sf_gtfs(), DATE, "09:00", "07:00")
    with pytest.raises(ValueError, match="date"):
        from_gtfs(create_sf_gtfs(), "05/01/2026", "07:00", "09:00")


def test_interpolated_times():
    """Times are only required at the timepoints: the others are interpolated
    along the stop sequence."""
    tables = create_sf_gtfs()
    st = tables["stop_times"]
    middle = (st["trip_id"].str.startswith("2_")) & (st["stop_id"] == "X")
    st.loc[middle, ["arrival_time", "departure_time"]] = np.nan
    net = from_gtfs(tables, DATE, "07:00", "09:00")
    rides = net.edges[(net.edges["kind"] == "ride") & (net.edges["line_id"] == "2:0:0")]
    # A - Y takes 13 minutes: 6.5 minutes on each segment
    assert rides["trav_time"].tolist() == [390.0, 390.0]


def test_dwell_times():
    tables = create_sf_gtfs()
    st = tables["stop_times"]
    at_x = (st["trip_id"].str.startswith("2_")) & (st["stop_id"] == "X")
    # departure one minute after the arrival at X
    st.loc[at_x, "departure_time"] = st.loc[at_x, "departure_time"].map(
        lambda t: str(pd.Timedelta(t) + pd.Timedelta(minutes=1)).split(" ")[-1]
    )
    net = from_gtfs(tables, DATE, "07:00", "09:00")
    edges = net.edges[net.edges["line_id"] == "2:0:0"]
    assert edges.loc[edges["kind"] == "dwell", "trav_time"].tolist() == [60.0]
    assert edges.loc[edges["kind"] == "ride", "trav_time"].tolist() == [420.0, 300.0]


def test_route_types():
    tables = create_sf_gtfs()
    tables["routes"].loc[tables["routes"]["route_id"] == "1", "route_type"] = 1
    net = from_gtfs(tables, DATE, "07:00", "09:00", route_types=[1])
    assert net.lines["route_id"].tolist() == ["1"]


# walking and zones --------------------------------------------------------- #


def close_stops_feed() -> dict:
    """The network of Spiess and Florian with X and Y 100 m apart."""
    tables = create_sf_gtfs()
    stops = tables["stops"]
    stops.loc[stops["stop_id"] == "Y", "stop_lat"] = 0.01 + 100.0 / 111_195.0
    return tables


def test_walking_edges():
    net = from_gtfs(close_stops_feed(), DATE, "07:00", "09:00", walk_speed=1.25)
    walk = net.edges[net.edges["kind"] == "walk"]
    assert sorted(zip(walk["from_stop_id"], walk["to_stop_id"], strict=True)) == [
        ("X", "Y"),
        ("Y", "X"),
    ]
    assert walk["trav_time"].to_numpy() == pytest.approx([80.0, 80.0], rel=1e-3)
    assert np.isinf(walk["freq"]).all()
    none = from_gtfs(close_stops_feed(), DATE, "07:00", "09:00", max_walk_distance=0.0)
    assert (none.edges["kind"] != "walk").all()


def test_zones_and_assignment():
    zones = pd.DataFrame(
        {
            "zone_id": ["za", "zb", "far"],
            "lon": [0.001, 0.0, 0.05],
            "lat": [0.0, 0.03, 0.03],
        }
    )
    net = from_gtfs(create_sf_gtfs(), DATE, "07:00", "09:00", zones=zones)
    assert net.zones["n_stops"].tolist() == [1, 1, 1]
    connectors = net.edges[net.edges["kind"] == "connector"]
    assert len(connectors) == 6
    # 'far' is 5.5 km from B, beyond the connector distance: nearest stop
    far = connectors[connectors["head"] == net.zone_destination("far")]
    assert far["from_stop_id"].tolist() == ["B"]
    # the zones are not crossed: no edge into an origin, none out of a destination
    origins = set(net.zones["origin_vertex"])
    destinations = set(net.zones["destination_vertex"])
    assert not origins.intersection(net.edges["head"])
    assert not destinations.intersection(net.edges["tail"])
    # with zero-time edges, the volumes used to be lost on ties of u_j + c_a
    # (1 arrived out of 2): they are loaded in a topological order
    res = net.assign(
        pd.DataFrame(
            {
                "origin": ["za", "za", "zb"],
                "destination": ["zb", "far", "zb"],  # zb -> zb is not assigned
                "volume": [3.0, 1.0, 5.0],
            }
        )
    )
    into = res.groupby("head")["volume"].sum()
    assert into[net.zone_destination("zb")] == pytest.approx(3.0)
    assert into[net.zone_destination("far")] == pytest.approx(1.0)
    with pytest.raises(KeyError, match="zone"):
        net.zone_origin("nowhere")
    with pytest.raises(KeyError, match="zone"):
        net.zone_destination("nowhere")
    with pytest.raises(KeyError, match="stop"):
        net.stop_vertex("nowhere")


def test_demand_conservation():
    """Every trip arrives, and as many travellers board as alight."""
    zones = pd.DataFrame(
        {
            "zone_id": [1, 2, 3, 4],
            "lon": [0.0, 0.0, 0.0, 0.0],
            "lat": [0.0, 0.0102, 0.0198, 0.03],
        }
    )
    net = from_gtfs(close_stops_feed(), DATE, "07:00", "09:00", zones=zones)
    rng = np.random.default_rng(0)
    # the lines run from A to B: the zones are numbered in this order
    pairs = [(o, d) for o in range(1, 5) for d in range(1, 5) if o < d]
    demand = pd.DataFrame(pairs, columns=["origin", "destination"])
    demand["volume"] = rng.uniform(1.0, 10.0, len(demand))
    res = net.assign(demand)
    arrived = res[res["head"].isin(net.zones["destination_vertex"])]["volume"].sum()
    left = res[res["tail"].isin(net.zones["origin_vertex"])]["volume"].sum()
    assert arrived == pytest.approx(demand["volume"].sum())
    assert left == pytest.approx(demand["volume"].sum())
    by_kind = res.groupby("kind")["volume"].sum()
    assert by_kind["boarding"] == pytest.approx(by_kind["alighting"])


def test_assign_by_stop_and_errors():
    net = sf_network()
    demand = pd.DataFrame({"o": ["A", "X"], "d": ["B", "B"], "v": [1.0, 2.0]})
    res = net.assign(demand, origin="o", destination="d", volume="v")
    assert res.loc[
        res["head"] == net.stop_vertex("B"), "volume"
    ].sum() == pytest.approx(3.0)
    with pytest.raises(ValueError, match="no zones"):
        net.assign(demand, origin="o", destination="d", volume="v", by="zone")
    with pytest.raises(KeyError, match="column"):
        net.assign(demand)


def test_unreachable_demand_warns():
    net = sf_network()
    demand = pd.DataFrame(
        {"origin": ["A", "B"], "destination": ["B", "A"], "volume": [1.0, 2.0]}
    )
    with pytest.warns(UserWarning, match="demand of 2 could not be assigned"):
        res = net.assign(demand)
    assert res.loc[
        res["head"] == net.stop_vertex("B"), "volume"
    ].sum() == pytest.approx(1.0)
