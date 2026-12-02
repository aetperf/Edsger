# Transit assignment

The `HyperpathGenerating` class implements the algorithm of [Spiess and Florian (1989)](https://doi.org/10.1016/0191-2615(89)90034-9) for frequency-based transit networks. Each edge has a travel time and a frequency. At a stop, a traveller boards the first vehicle to come among a set of attractive lines, so the travel time includes an expected waiting time, and the demand is split between the lines in proportion to their frequencies.

| Column | Type | Content |
|---|---|---|
| `tail` | integer | Start vertex of the edge |
| `head` | integer | End vertex of the edge |
| `trav_time` | float | Travel time on the edge |
| `freq` | float | Frequency of the edge, in vehicles per unit of travel time |

In the following network, times are in minutes. A direct line goes from vertex 0 to vertex 2 in 25 minutes, every 12 minutes. Another line goes from 0 to 1 in 7 minutes, every 12 minutes, and a third one from 1 to 2 in 10 minutes, every 6 minutes.

```python
import pandas as pd

from edsger import HyperpathGenerating

transit = pd.DataFrame(
    {
        "tail": [0, 0, 1],
        "head": [2, 1, 2],
        "trav_time": [25.0, 7.0, 10.0],
        "freq": [1 / 12, 1 / 12, 1 / 6],
    }
)
hp = HyperpathGenerating(transit)
hp.run(origin=0, destination=2, volume=100.0)
```

The `run` method returns nothing. The expected travel time from each vertex to the destination is stored in `u_i_vec`.

```python
hp.u_i_vec
```

% output

    array([30., 16.,  0.])

% /output

From vertex 1, the expected waiting time is 6 minutes and the ride takes 10 minutes. From vertex 0, both lines are attractive: the first vehicle comes after 6 minutes on average, and half of the travellers end up on each line, with 25 and 23 minutes left to the destination. The edge volumes are stored in the `volume` column of the `edges` dataframe.

```python
hp.edges[["tail", "head", "volume"]]
```

% output

       tail  head  volume
    0     0     2    50.0
    1     0     1    50.0
    2     1     2    50.0

% /output

Several origins can be assigned in one run, with one volume per origin.

```python
hp.run(origin=[0, 1], destination=2, volume=[100.0, 50.0])
hp.edges[["tail", "head", "volume"]]
```

% output

       tail  head  volume
    0     0     2    50.0
    1     0     1    50.0
    2     1     2   100.0

% /output


For a complete network with stops, lines and transfers, see the [transit assignment example](../examples/transit_assignment.md).

## From a GTFS feed

`edsger.gtfs.from_gtfs` builds the network from a [GTFS](https://gtfs.org) feed, the format in which transit agencies publish their timetables. It selects the trips running on a date and leaving their first stop within a time period, and groups them into lines: the trips of a route with the same sequence of stops. A line gets the mean travel and dwell times of its trips, and a frequency equal to its number of departures in the period divided by the length of the period.

The feed is a zip file, a directory of GTFS text files, or a dict of DataFrames. `create_sf_gtfs` gives the network of Spiess and Florian in this format: four stops, A, X, Y and B, and four lines running from 07:00 to 09:00 on weekdays.

```python
from edsger.gtfs import from_gtfs
from edsger.networks import create_sf_gtfs

net = from_gtfs(create_sf_gtfs(), date="2026-01-05", start="07:00", end="09:00")
net
```

% output

    TransitNetwork(n_stops=4, n_lines=4, n_zones=0, vertex_count=16, n_edges=20)

% /output

```python
net.lines[["line_id", "route_id", "n_stops", "n_trips", "headway"]]
```

% output

      line_id route_id  n_stops  n_trips  headway
    0   1:0:0        1        2       10    720.0
    1   2:0:0        2        3       10    720.0
    2   3:0:0        3        3        4   1800.0
    3   4:0:0        4        2       20    360.0

% /output

Each stop is a vertex, and each line has a departure and an arrival vertex at each of its stops. The edges have a `kind`: `boarding`, from a stop onto a line, with the frequency of the line; `ride`, from one stop of a line to the next; `dwell`, staying on board at a stop; `alighting`; and `walk`, between stops closer than `max_walk_distance` (200 m by default). The times are in seconds.

```python
net.edges.head(8)
```

% output

       tail  head  trav_time      freq      kind line_id from_stop_id to_stop_id
    0     0     4        0.0  0.002778  boarding   1:0:0            A          A
    1     0     5        0.0  0.002778  boarding   2:0:0            A          A
    2     2     6        0.0  0.002778  boarding   2:0:0            X          X
    3     2     7        0.0  0.001111  boarding   3:0:0            X          X
    4     3     8        0.0  0.001111  boarding   3:0:0            Y          Y
    5     3     9        0.0  0.005556  boarding   4:0:0            Y          Y
    6     4    10     1500.0       inf      ride   1:0:0            A          B
    7     5    11      420.0       inf      ride   2:0:0            A          X

% /output

`net.edges` is ready for `HyperpathGenerating`, and `stop_vertex` gives the vertex of a stop. The expected travel time from A to B is the one of the paper, 27.75 minutes:

```python
hp = HyperpathGenerating(net.edges)
hp.run(origin=net.stop_vertex("A"), destination=net.stop_vertex("B"), volume=1.0)
float(hp.u_i_vec[net.stop_vertex("A")]) / 60.0
```

% output

    27.750000000000057

% /output

The waiting time at a stop is half the combined headway of the attractive lines, as in the paper: `waiting_factor=1.0` makes it the full headway.

### Zones and demand matrices

The demand of a transport model is usually given between zones. With `zones`, a DataFrame of `zone_id`, `lon` and `lat`, each zone is connected by walking edges to the stops within `max_connector_distance` (500 m by default), or to its nearest stop. `assign` then loads a demand matrix with the Spiess & Florian algorithm, one destination at a time, and returns the edges with their `volume`.

```python
import pandas as pd

zones = pd.DataFrame(
    {"zone_id": ["north", "south"], "lon": [0.0, 0.0], "lat": [-0.002, 0.032]}
)
net = from_gtfs(create_sf_gtfs(), "2026-01-05", "07:00", "09:00", zones=zones)
demand = pd.DataFrame(
    {"origin": ["north"], "destination": ["south"], "volume": [120.0]}
)
loaded = net.assign(demand)
loaded.loc[
    loaded["kind"] == "ride", ["line_id", "from_stop_id", "to_stop_id", "volume"]
]
```

% output

       line_id from_stop_id to_stop_id  volume
    6    1:0:0            A          B    60.0
    7    2:0:0            A          X    60.0
    8    2:0:0            X          Y    60.0
    9    3:0:0            X          Y     0.0
    10   3:0:0            Y          B    10.0
    11   4:0:0            Y          B    50.0

% /output

Each zone has an origin vertex, with edges to its stops, and a destination vertex, with edges from its stops, so that no path goes through a zone. A demand that cannot reach its destination is reported with a warning.

On the GTFS feed of the Boston area (7,000 stops, 431 lines in the morning peak), `from_gtfs` builds the network in about 4 seconds, and the assignment of 2,000 origin-destination pairs between 200 zones takes about 2 seconds.
