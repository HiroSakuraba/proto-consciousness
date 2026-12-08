"""Grid neighborhood and shortest paths for the stage B lattice.

Message-cut removes a cut-set of edges. Forwarding follows the shortest path
and does not route around a missing edge: if the next hop is gone, the packet
is dropped. On the 2×4 lattice the cut between column 1 and column 2
disconnects the actor (cell 0) from the window (cell 3).
"""

from __future__ import annotations

from collections import deque

from .contract import LATTICE_COLS, LATTICE_N, LATTICE_ROWS


def cell_of(index: int, cols: int = LATTICE_COLS) -> tuple[int, int]:
    return divmod(index, cols)


def index_of(row: int, col: int, cols: int = LATTICE_COLS) -> int:
    return row * cols + col


def neighbors(index: int, rows: int = LATTICE_ROWS, cols: int = LATTICE_COLS) -> list[int]:
    r, c = cell_of(index, cols)
    out = []
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < rows and 0 <= cc < cols:
            out.append(index_of(rr, cc, cols))
    return out


def all_edges(rows: int = LATTICE_ROWS, cols: int = LATTICE_COLS) -> list[tuple[int, int]]:
    edges = []
    n = rows * cols
    for i in range(n):
        for j in neighbors(i, rows, cols):
            if i < j:
                edges.append((i, j))
    return edges


def normalize_edge(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def column_cut(cols: int = LATTICE_COLS, rows: int = LATTICE_ROWS, between: tuple[int, int] = (1, 2)) -> frozenset[tuple[int, int]]:
    """Every edge crossing from one column to the next."""
    left, right = between
    blocked = []
    for r in range(rows):
        a = index_of(r, left, cols)
        b = index_of(r, right, cols)
        blocked.append(normalize_edge(a, b))
    return frozenset(blocked)


def edge_open(i: int, j: int, blocked: frozenset[tuple[int, int]]) -> bool:
    return normalize_edge(i, j) not in blocked


def shortest_path(
    src: int,
    dst: int,
    blocked: frozenset[tuple[int, int]] = frozenset(),
    rows: int = LATTICE_ROWS,
    cols: int = LATTICE_COLS,
) -> list[int] | None:
    if src == dst:
        return [src]
    n = rows * cols
    if not (0 <= src < n and 0 <= dst < n):
        return None
    prev = {src: None}
    q = deque([src])
    while q:
        cur = q.popleft()
        for nxt in neighbors(cur, rows, cols):
            if nxt in prev or not edge_open(cur, nxt, blocked):
                continue
            prev[nxt] = cur
            if nxt == dst:
                path = [dst]
                while path[-1] != src:
                    path.append(prev[path[-1]])
                path.reverse()
                return path
            q.append(nxt)
    return None


def next_hop(
    src: int,
    dst: int,
    blocked: frozenset[tuple[int, int]] = frozenset(),
    rows: int = LATTICE_ROWS,
    cols: int = LATTICE_COLS,
) -> int | None:
    path = shortest_path(src, dst, blocked, rows, cols)
    if path is None or len(path) < 2:
        return None
    return path[1]


def hop_count(
    src: int,
    dst: int,
    blocked: frozenset[tuple[int, int]] = frozenset(),
    rows: int = LATTICE_ROWS,
    cols: int = LATTICE_COLS,
) -> int | None:
    path = shortest_path(src, dst, blocked, rows, cols)
    if path is None:
        return None
    return len(path) - 1
