"""Local TNTP input for networks in which every vertex permits through traffic."""

import csv
import re
from pathlib import Path

import numpy as np

from ._validation import demand_matrix
from .network import BPR, Network

_BPR_FIELD_COUNT = 7  # TNTP prefix through the power exponent, inclusive.


def read_network(path):
    """Parse the TNTP link fields used by BPR. Ignore speed, toll and link type."""
    meta, rows = {}, []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("~"):
            continue
        if line.startswith("<"):
            match = re.match(r"<([^>]+)>\s*(\d+)", line)
            if match:
                meta[match[1].upper()] = int(match[2])
            continue
        fields = line.rstrip(";").split()
        if len(fields) < _BPR_FIELD_COUNT:
            raise ValueError(f"incomplete TNTP link: {line}")
        rows.append(
            (int(fields[0]) - 1, int(fields[1]) - 1, *map(float, fields[2:_BPR_FIELD_COUNT]))
        )
    if meta.get("FIRST THRU NODE", 1) != 1:
        raise ValueError("networks with restricted through nodes are unsupported")
    if not rows or len(rows) != meta.get("NUMBER OF LINKS", len(rows)):
        raise ValueError("missing links or inconsistent link count")
    tail, head, capacity, _, free_time, alpha, beta = zip(*rows, strict=True)
    return Network(meta["NUMBER OF NODES"], tail, head, BPR(capacity, free_time, alpha, beta))


def read_od(path, n):
    """Parse CSV with one-based O,D,Ton fields. Sum repeated records."""
    demand = np.zeros((n, n))
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"O", "D", "Ton"}.issubset(reader.fieldnames or ()):
            raise ValueError("CSV must have O,D,Ton headers")
        for record in reader:
            origin, destination, trips = (
                int(record["O"]) - 1,
                int(record["D"]) - 1,
                float(record["Ton"]),
            )
            if not (0 <= origin < n and 0 <= destination < n and 0 <= trips < np.inf):
                raise ValueError(f"invalid trip record: {record}")
            demand[origin, destination] += trips
    return demand_matrix(demand, n)


def read_trips(path, n):
    """Read the one-based Origin blocks of a TNTP trips file."""
    demand = np.zeros((n, n))
    origin = None
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith(("<", "~")):
            continue
        if line.lower().startswith("origin"):
            origin = int(line.split()[1]) - 1
            if not 0 <= origin < n:
                raise ValueError("invalid origin")
            continue
        if origin is None:
            raise ValueError("missing Origin header")
        for entry in line.split(";"):
            if not entry.strip():
                continue
            node_id, volume = entry.split(":")
            destination, trips = int(node_id) - 1, float(volume)
            if not (0 <= destination < n and 0 <= trips < np.inf):
                raise ValueError("invalid trip")
            demand[origin, destination] += trips
    if origin is None:
        raise ValueError("missing Origin header")
    return demand_matrix(demand, n)
