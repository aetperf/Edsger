"""Module dedicated to the generation of small networks, for testing purposes."""

from io import StringIO

import numpy as np
import pandas as pd


class SiouxFalls:
    """
    The Sioux Falls road network, a classical test network of the traffic
    assignment literature, with 24 vertices and 76 edges.

    Examples
    --------
    >>> from edsger.networks import SiouxFalls
    >>> SiouxFalls().edges.head(3)
       tail  head  trav_time
    0     0     1   6.000816
    1     0     2   4.008691
    2     1     0   6.000834
    """

    @property
    def edges(self) -> pd.DataFrame:
        """The edges of the network, as a pandas DataFrame with the columns 'tail',
        'head' and 'trav_time'."""
        siouxfalls_graph_edges_csv = StringIO(
            """tail,head,trav_time
            0,1,6.00081623735432
            0,2,4.008690750207941
            1,0,6.000834122995382
            1,5,6.573598255386801
            2,0,4.008586653499848
            2,3,4.2694018322732905
            2,11,4.0201791556206405
            3,2,4.271267755875735
            3,4,2.3153741062577957
            3,10,7.1333004801798925
            4,3,2.317072228350169
            4,5,9.99822520770989
            4,8,9.651310705326
            5,1,6.599517667370174
            5,4,10.020702556347622
            5,7,14.690955002063726
            6,7,5.55216038110299
            6,17,2.0622256872131777
            7,5,14.824159517828813
            7,6,5.5014129625630845
            7,8,15.17470751467586
            7,15,10.729473525552692
            8,4,9.670154559500556
            8,7,15.03786950444767
            8,9,5.682533051602025
            9,8,5.717243386296829
            9,10,12.405689451182845
            9,14,13.722370282505468
            9,15,20.084809978398383
            9,16,16.308017150740422
            10,3,7.223024555194135
            10,9,12.203254534036494
            10,11,13.590227634461067
            10,13,13.691285688495954
            11,2,4.019790487445956
            11,10,13.735155648868584
            11,12,3.022796543682372
            12,11,3.023479671561587
            12,23,17.661007722734873
            13,10,13.842645045035516
            13,14,12.23433912804607
            13,22,9.079344311718367
            14,9,13.811560451025963
            14,13,12.374604857173304
            14,18,4.326212079332104
            14,21,9.08814367305963
            15,7,10.778811570380917
            15,9,20.236275698759837
            15,16,9.501458490999475
            15,17,3.1634648042599296
            16,9,16.308017150740422
            16,15,9.472854415655233
            16,18,7.436626799094368
            17,6,2.063186385018009
            17,15,3.1658348757764214
            17,19,4.2593710873324016
            18,14,4.335530792063869
            18,16,7.41227403532956
            18,19,9.459063508153196
            19,17,4.260230067055197
            19,18,9.515249398501572
            19,20,8.165660812781299
            19,21,7.713130000305229
            20,19,8.081635689665607
            20,21,4.213505826088517
            20,23,11.924059828422909
            21,14,9.057167182746477
            21,19,7.713130000305229
            21,20,4.201049855811011
            21,22,12.36580549583202
            22,13,9.065966544087727
            22,21,12.243138489387317
            22,23,3.759304188401893
            23,12,17.617020723058587
            23,20,11.752579405401582
            23,22,3.722946742102766"""
        )
        graph_edges = pd.read_csv(
            siouxfalls_graph_edges_csv,
            sep=",",
            dtype={"tail": np.uint32, "head": np.uint32, "trav_time": np.float64},
        )
        return graph_edges


def create_sf_network(
    dwell_time: float = 1.0e-6, board_alight_ratio: float = 0.5
) -> pd.DataFrame:
    """
    Transit network of the example of Spiess and Florian (1989).

    The four stops and four lines of the paper are expanded into a graph with
    16 vertices and 24 edges: stop vertices, boarding and alighting vertices,
    and edges for boarding, alighting, riding, dwelling and transferring.
    Times are in seconds.

    Parameters
    ----------
    dwell_time : float, optional (default=1.0e-6)
        Time spent by a vehicle at a stop.
    board_alight_ratio : float, optional (default=0.5)
        Boarding time and alighting time, each as a fraction of the dwell
        time.

    Returns
    -------
    pandas.DataFrame
        The edges, with the columns 'tail', 'head', 'trav_time', 'freq' and
        'volume_ref'. The last one is the edge volume given in the paper for
        a demand of 1 from vertex 0 to vertex 12.

    References
    ----------
    Spiess, H. and Florian, M. (1989). Optimal strategies: a new assignment
    model for transit networks. Transportation Research Part B 23(2), 83-102.
    """

    boarding_time = board_alight_ratio * dwell_time
    alighting_time = board_alight_ratio * dwell_time

    line1_freq = 1.0 / (60.0 * 12.0)
    line2_freq = 1.0 / (60.0 * 12.0)
    line3_freq = 1.0 / (60.0 * 30.0)
    line4_freq = 1.0 / (60.0 * 6.0)

    # stop A
    # 0 stop vertex
    # 1 boarding vertex64
    # 2 boarding vertex

    # stop X
    # 3 stop vertex
    # 4 boarding vertex
    # 5 alighting vertex
    # 6 boarding vertex

    # stop Y
    # 7  stop vertex
    # 8  boarding vertex
    # 9  alighting vertex
    # 10 boarding vertex
    # 11 alighting vertex

    # stop B
    # 12 stop vertex
    # 13 alighting vertex
    # 14 alighting vertex
    # 15 alighting vertex

    tail = []
    head = []
    trav_time = []
    freq = []
    vol = []

    # edge 0
    # stop A : to line 1
    # boarding edge
    tail.append(0)
    head.append(2)
    freq.append(line1_freq)
    trav_time.append(boarding_time)
    vol.append(0.5)

    # edge 1
    # stop A : to line 2
    # boarding edge
    tail.append(0)
    head.append(1)
    freq.append(line2_freq)
    trav_time.append(boarding_time)
    vol.append(0.5)

    # edge 2
    # line 1 : first segment
    # on-board edge
    tail.append(2)
    head.append(15)
    freq.append(np.inf)
    trav_time.append(25.0 * 60.0)
    vol.append(0.5)

    # edge 3
    # line 2 : first segment
    # on-board edge
    tail.append(1)
    head.append(5)
    freq.append(np.inf)
    trav_time.append(7.0 * 60.0)
    vol.append(0.5)

    # edge 4
    # stop X : from line 2
    # alighting edge
    tail.append(5)
    head.append(3)
    freq.append(np.inf)
    trav_time.append(alighting_time)
    vol.append(0.0)

    # edge 5
    # stop X : in line 2
    # dwell edge
    tail.append(5)
    head.append(6)
    freq.append(np.inf)
    trav_time.append(dwell_time)
    vol.append(0.5)

    # edge 6
    # stop X : from line 2 to line 3
    # transfer edge
    tail.append(5)
    head.append(4)
    freq.append(line3_freq)
    trav_time.append(dwell_time)
    vol.append(0.0)

    # edge 7
    # stop X : to line 2
    # boarding edge
    tail.append(3)
    head.append(6)
    freq.append(line2_freq)
    trav_time.append(boarding_time)
    vol.append(0.0)

    # edge 8
    # stop X : to line 3
    # boarding edge
    tail.append(3)
    head.append(4)
    freq.append(line3_freq)
    trav_time.append(boarding_time)
    vol.append(0.0)

    # edge 9
    # line 2 : second segment
    # on-board edge
    tail.append(6)
    head.append(11)
    freq.append(np.inf)
    trav_time.append(6.0 * 60.0)
    vol.append(0.5)

    # edge 10
    # line 3 : first segment
    # on-board edge
    tail.append(4)
    head.append(9)
    freq.append(np.inf)
    trav_time.append(4.0 * 60.0)
    vol.append(0.0)

    # edge 11
    # stop Y : from line 3
    # alighting edge
    tail.append(9)
    head.append(7)
    freq.append(np.inf)
    trav_time.append(alighting_time)
    vol.append(0.0)

    # edge 12
    # stop Y : from line 2
    # alighting edge
    tail.append(11)
    head.append(7)
    freq.append(np.inf)
    trav_time.append(alighting_time)
    vol.append(0.0)

    # edge 13
    # stop Y : from line 2 to line 3
    # transfer edge
    tail.append(11)
    head.append(10)
    freq.append(line3_freq)
    trav_time.append(dwell_time)
    vol.append(0.0833333333333)

    # edge 14
    # stop Y : from line 2 to line 4
    # transfer edge
    tail.append(11)
    head.append(8)
    freq.append(line4_freq)
    trav_time.append(dwell_time)
    vol.append(0.4166666666666)

    # edge 15
    # stop Y : from line 3 to line 4
    # transfer edge
    tail.append(9)
    head.append(8)
    freq.append(line4_freq)
    trav_time.append(dwell_time)
    vol.append(0.0)

    # edge 16
    # stop Y : in line 3
    # dwell edge
    tail.append(9)
    head.append(10)
    freq.append(np.inf)
    trav_time.append(dwell_time)
    vol.append(0.0)

    # edge 17
    # stop Y : to line 3
    # boarding edge
    tail.append(7)
    head.append(10)
    freq.append(line3_freq)
    trav_time.append(boarding_time)
    vol.append(0.0)

    # edge 18
    # stop Y : to line 4
    # boarding edge
    tail.append(7)
    head.append(8)
    freq.append(line4_freq)
    trav_time.append(boarding_time)
    vol.append(0.0)

    # edge 19
    # line 3 : second segment
    # on-board edge
    tail.append(10)
    head.append(14)
    freq.append(np.inf)
    trav_time.append(4.0 * 60.0)
    vol.append(0.0833333333333)

    # edge 20
    # line 4 : first segment
    # on-board edge
    tail.append(8)
    head.append(13)
    freq.append(np.inf)
    trav_time.append(10.0 * 60.0)
    vol.append(0.4166666666666)

    # edge 21
    # stop Y : from line 1
    # alighting edge
    tail.append(15)
    head.append(12)
    freq.append(np.inf)
    trav_time.append(alighting_time)
    vol.append(0.5)

    # edge 22
    # stop Y : from line 3
    # alighting edge
    tail.append(14)
    head.append(12)
    freq.append(np.inf)
    trav_time.append(alighting_time)
    vol.append(0.0833333333333)

    # edge 23
    # stop Y : from line 4
    # alighting edge
    tail.append(13)
    head.append(12)
    freq.append(np.inf)
    trav_time.append(alighting_time)
    vol.append(0.4166666666666)

    edges = pd.DataFrame(
        data={
            "tail": tail,
            "head": head,
            "trav_time": trav_time,
            "freq": freq,
            "volume_ref": vol,
        }
    )
    # waiting time is in average half of the period
    edges["freq"] *= 2.0

    return edges


def generate_random_network(
    n_edges: int = 100,
    n_verts: int = 20,
    seed: int = 124,
    sort: bool = True,
    allow_negative_weights: bool = False,
    negative_weight_ratio: float = 0.3,
    weight_range: tuple[float, float] = (0.1, 1.0),
) -> pd.DataFrame:
    """
    Generate a random network with a specified number of edges and vertices.

    Parameters
    ----------
    n_edges : int, optional
        The number of edges in the network. Default is 100.
    n_verts : int, optional
        The number of vertices in the network. Default is 20.
    seed : int, optional
        The seed for the random number generator. Default is 124.
    sort : bool, optional
        Whether to sort the edges by tail and head vertices. Default is True.
    allow_negative_weights : bool, optional
        Whether to allow negative edge weights. Default is False (positive weights only).
    negative_weight_ratio : float, optional
        Proportion of edges that should have negative weights when allow_negative_weights=True.
        Must be between 0.0 and 1.0. Default is 0.3 (30% negative).
    weight_range : tuple of float, optional
        Range of absolute values for weights as (min, max). Default is (0.1, 1.0).
        When allow_negative_weights=True, negative weights will be in range (-max, -min).

    Returns
    -------
    edges : pandas.DataFrame
        A DataFrame containing the edges of the network with columns 'tail', 'head', and 'weight'.

    Examples
    --------
    Generate a graph with positive weights only (default):

    >>> generate_random_network(n_edges=5, n_verts=3, seed=42)
       tail  head    weight
    0     0     2  0.975622
    1     1     0  0.128114
    2     1     0  0.450386
    3     1     2  0.786064
    4     2     0  0.761140

    Generate a graph with mixed positive and negative weights:

    >>> generate_random_network(n_edges=5, n_verts=3, seed=42,
    ...                        allow_negative_weights=True, negative_weight_ratio=0.4)
       tail  head    weight
    0     0     2  0.978060
    1     1     0  0.215302
    2     1     0  0.505347
    3     1     2 -0.807458
    4     2     0 -0.785026

    Notes
    -----
    The 'tail' and 'head' columns represent the source and destination vertices of each edge,
    respectively. The 'weight' column represents the weight of each edge.

    When allow_negative_weights=False (default), weights are random floats between
    weight_range[0] and weight_range[1].

    When allow_negative_weights=True, approximately negative_weight_ratio proportion of edges
    will have negative weights, useful for testing algorithms like Bellman-Ford that support
    negative edge weights.

    If `sort` is True, the DataFrame is sorted by the 'tail' and 'head' columns and the index
    is reset.
    """
    # Validate parameters
    if not 0.0 <= negative_weight_ratio <= 1.0:
        raise ValueError("negative_weight_ratio must be between 0.0 and 1.0")
    if (
        len(weight_range) != 2
        or weight_range[0] <= 0
        or weight_range[1] <= weight_range[0]
    ):
        raise ValueError("weight_range must be (min, max) with 0 < min < max")

    rng = np.random.default_rng(seed=seed)
    tail = rng.integers(low=0, high=n_verts, size=n_edges)
    head = rng.integers(low=0, high=n_verts, size=n_edges)

    # Generate weights
    if allow_negative_weights:
        # Generate weights in the specified range
        weight = rng.uniform(low=weight_range[0], high=weight_range[1], size=n_edges)

        # Randomly select edges to have negative weights
        n_negative = int(n_edges * negative_weight_ratio)
        if n_negative > 0:
            negative_indices = rng.choice(n_edges, size=n_negative, replace=False)
            weight[negative_indices] *= -1
    else:
        # Original behavior: positive weights in range [weight_range[0], weight_range[1]]
        if weight_range == (0.1, 1.0):
            # Keep backward compatibility for default case
            weight = rng.random(size=n_edges)
        else:
            weight = rng.uniform(
                low=weight_range[0], high=weight_range[1], size=n_edges
            )

    edges = pd.DataFrame(data={"tail": tail, "head": head, "weight": weight})
    if sort:
        edges = edges.sort_values(by=["tail", "head"])
        edges = edges.reset_index(drop=True)
    return edges


def create_sf_gtfs() -> dict[str, pd.DataFrame]:
    """
    Create the network of Spiess and Florian (1989) as a GTFS feed.

    Four stops, A, X, Y and B, about 1.1 km apart, are served by four lines
    between 07:00 and 09:00 on weekdays:

    ====  ===========  ===================  =======
    Line  Route        Ride times (min)     Headway
    ====  ===========  ===================  =======
    1     A - B        25                   12 min
    2     A - X - Y    7, 6                 12 min
    3     X - Y - B    4, 4                 30 min
    4     Y - B        10                   6 min
    ====  ===========  ===================  =======

    Lines 1 to 3 are given trip by trip, line 4 with a headway
    (frequencies.txt). With `edsger.gtfs.from_gtfs`, the expected travel time
    from A to B is the one of the paper, 27.75 minutes.

    Returns
    -------
    dict of pandas.DataFrame
        The tables 'agency', 'stops', 'routes', 'trips', 'stop_times',
        'calendar' and 'frequencies', which `from_gtfs` accepts as a feed.
        `to_csv(f"{name}.txt", index=False)` on each table writes the feed.

    Examples
    --------
    >>> from edsger.gtfs import from_gtfs
    >>> net = from_gtfs(create_sf_gtfs(), "2026-01-05", "07:00", "09:00")
    >>> net
    TransitNetwork(n_stops=4, n_lines=4, n_zones=0, vertex_count=16, n_edges=20)
    """
    agency = pd.DataFrame(
        {
            "agency_id": ["SF"],
            "agency_name": ["Spiess and Florian"],
            "agency_url": ["https://doi.org/10.1016/0191-2615(89)90034-9"],
            "agency_timezone": ["UTC"],
        }
    )
    stops = pd.DataFrame(
        {
            "stop_id": ["A", "X", "Y", "B"],
            "stop_name": ["A", "X", "Y", "B"],
            "stop_lat": [0.0, 0.01, 0.02, 0.03],
            "stop_lon": [0.0, 0.0, 0.0, 0.0],
        }
    )
    routes = pd.DataFrame(
        {
            "route_id": ["1", "2", "3", "4"],
            "agency_id": "SF",
            "route_short_name": ["1", "2", "3", "4"],
            "route_type": 3,
        }
    )
    calendar = pd.DataFrame(
        {
            "service_id": ["weekday"],
            "monday": [1],
            "tuesday": [1],
            "wednesday": [1],
            "thursday": [1],
            "friday": [1],
            "saturday": [0],
            "sunday": [0],
            "start_date": ["20260101"],
            "end_date": ["20261231"],
        }
    )

    def clock(seconds: float) -> str:
        seconds = int(round(seconds))
        return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"

    # stops and cumulated ride times in minutes, headway in minutes
    lines = {
        "1": (["A", "B"], [0, 25], 12),
        "2": (["A", "X", "Y"], [0, 7, 13], 12),
        "3": (["X", "Y", "B"], [0, 4, 8], 30),
        "4": (["Y", "B"], [0, 10], 6),
    }
    trips, stop_times = [], []
    start, end = 7 * 3600, 9 * 3600
    for route_id, (line_stops, times, headway) in lines.items():
        # line 4 runs at a headway: one trip, repeated by frequencies.txt
        departures = [start] if route_id == "4" else range(start, end, headway * 60)
        for k, departure in enumerate(departures):
            trip_id = f"{route_id}_{k}"
            trips.append((route_id, "weekday", trip_id, "0"))
            for seq, (stop_id, minutes) in enumerate(
                zip(line_stops, times, strict=True)
            ):
                t = clock(departure + 60 * minutes)
                stop_times.append((trip_id, t, t, stop_id, seq + 1))
    trips_df = pd.DataFrame(
        trips, columns=["route_id", "service_id", "trip_id", "direction_id"]
    )
    stop_times_df = pd.DataFrame(
        stop_times,
        columns=[
            "trip_id",
            "arrival_time",
            "departure_time",
            "stop_id",
            "stop_sequence",
        ],
    )
    frequencies = pd.DataFrame(
        {
            "trip_id": ["4_0"],
            "start_time": [clock(start)],
            "end_time": [clock(end)],
            "headway_secs": [6 * 60],
        }
    )
    return {
        "agency": agency,
        "stops": stops,
        "routes": routes,
        "trips": trips_df,
        "stop_times": stop_times_df,
        "calendar": calendar,
        "frequencies": frequencies,
    }


# author : Francois Pacull
# copyright : Architecture & Performance
# email: francois.pacull@architecture-performance.fr
# license : MIT
