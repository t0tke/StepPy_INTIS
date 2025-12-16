from __future__ import annotations
import heapq
import random
from dataclasses import dataclass
from typing import Callable

from core.grid import Grid
from core.path import Path


@dataclass(slots=True)
class Agent:
    name: str

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        raise NotImplementedError


class ExampleAgent(Agent):

    def __init__(self):
        super().__init__("Example")

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        nodes = [start]
        while nodes[-1] != goal:
            r, c = nodes[-1]
            neighbors = grid.neighbors4(r, c)

            min_dist = min(grid.manhattan(t.pos, goal) for t in neighbors)
            best_tiles = [
                tile for tile in neighbors
                if grid.manhattan(tile.pos, goal) == min_dist
            ]
            best_tile = best_tiles[random.randint(0, len(best_tiles) - 1)]

            nodes.append(best_tile.pos)

        return Path(nodes)


class DFSAgent(Agent):

    def __init__(self):
        super().__init__("DFS")

    def direction_priority(self, t, curr):
        r, c = t.row, t.col
        r0, c0 = curr
        if r == r0 and c == c0 + 1:  # E
            return 0
        if r == r0 + 1 and c == c0:  # S
            return 1
        if r == r0 and c == c0 - 1:  # W
            return 2
        if r == r0 - 1 and c == c0:  # N
            return 3
        return 4

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        visited = set()
        stack = [start]
        parent = {start: None}

        curr=stack.pop()
        while curr != goal:

            visited.add(curr)

            neighbors = grid.neighbors4(curr[0], curr[1])
            neighbors.sort(key=lambda t: (t.cost, self.direction_priority(t, curr)))

            nxt = None
            for neighbor in reversed(neighbors):
                if neighbor.pos not in visited:
                    nxt=neighbor.pos
                    stack.append(nxt)
                    parent[nxt] = curr

            curr=stack.pop()

        if goal not in parent:
            return Path([])

        path = []
        cur = goal
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()

        return Path(path)

class BranchAndBoundAgent(Agent):

    def __init__(self):
        super().__init__("BranchAndBound")

    def path_cost(self, grid: Grid, curr_path):
        summary = 0
        for elem in curr_path:
            summary += grid.get(elem[0], elem[1]).cost
        return summary

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:

        start_cost = self.path_cost(grid, [start])
        heap = [(start_cost, 1, [start])]
        best_cost = {start: start_cost}

        while heap:
            curr_path_cost, curr_path_len, curr_path = heapq.heappop(heap)
            tail = curr_path[-1]

            if curr_path_cost != best_cost.get(tail):
                continue

            if tail == goal:
                return Path(curr_path)

            tails = grid.neighbors4(tail[0], tail[1])
            tails = [t for t in tails if t.pos not in curr_path]

            for t in tails:
                new_path = curr_path + [t.pos]
                new_path_cost = self.path_cost(grid, new_path)
                new_path_len = curr_path_len + 1

                if t.pos not in best_cost or new_path_cost < best_cost[t.pos]:
                    best_cost[t.pos] = new_path_cost
                    heapq.heappush(heap, (new_path_cost, new_path_len, new_path))

        return Path([])



class AStar(Agent):

    def __init__(self):
        super().__init__("AStar")

    def path_cost(self, grid: Grid, curr_path):
        summary = 0
        for elem in curr_path:
            summary += grid.get(elem[0], elem[1]).cost
        return summary

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:

        start_cost = self.path_cost(grid, [start])
        start_cumulative_cost = start_cost + grid.manhattan(start, goal)

        heap = [(start_cumulative_cost, 1, start_cost, [start])]

        best_cost = {start: start_cost}

        while heap:
            curr_path_cumulative_cost, curr_path_length, curr_path_cost, curr_path = heapq.heappop(heap)
            tail = curr_path[-1]

            if curr_path_cost != best_cost.get(tail):
                continue

            if tail == goal:
                return Path(curr_path)

            tails = grid.neighbors4(tail[0], tail[1])
            tails = [t for t in tails if t.pos not in curr_path]

            for t in tails:
                new_path = curr_path + [t.pos]
                new_path_cost = curr_path_cost + grid.get(t.pos[0], t.pos[1]).cost
                new_path_cumulative_cost = new_path_cost + grid.manhattan(t.pos, goal)
                new_path_len = curr_path_length + 1

                if t.pos not in best_cost or new_path_cost < best_cost[t.pos]:
                    best_cost[t.pos] = new_path_cost
                    heapq.heappush(heap, (new_path_cumulative_cost, new_path_len, new_path_cost, new_path))

        return Path([])


AGENTS: dict[str, Callable[[], Agent]] = {
    "Example": ExampleAgent,
    "DFS": DFSAgent,
    "BranchAndBound": BranchAndBoundAgent,
    "AStar": AStar
}


def create_agent(name: str) -> Agent:
    if name not in AGENTS:
        raise ValueError(f"Unknown agent '{name}'. Available: {', '.join(AGENTS.keys())}")
    return AGENTS[name]()
