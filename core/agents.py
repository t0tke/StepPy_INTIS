from __future__ import annotations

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

    def list_cost(self,grid: Grid, curr_list):
        summary = 0
        for elem in curr_list:
            summary+= grid.get(elem[0],elem[1]).cost
        return summary

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:

        lists: list[list[tuple[int, int]]] = [[start]]
        best_cost = {start: self.list_cost(grid, [start])}

        while lists and lists[0][-1] != goal:

            curr=lists.pop(0)

            tails= grid.neighbors4(curr[-1][0], curr[-1][1])

            tails = [t for t in tails if t.pos not in curr]

            for t in tails:
                new_path = curr + [t.pos]
                new_cost = self.list_cost(grid, new_path)

                if t.pos not in best_cost or new_cost < best_cost[t.pos]:
                    best_cost[t.pos] = new_cost
                    lists.append(new_path)

            lists.sort(key=lambda path: (self.list_cost(grid, path), len(path)))

        if len(lists) == 0: return Path([])
        return Path(lists.pop(0))


class AStar(Agent):

    def __init__(self):
        super().__init__("AStar")

    def list_cost_with_heuristic(self,grid: Grid, curr_list,goal):
        summary = 0
        for elem in curr_list:
            summary+= grid.get(elem[0],elem[1]).cost
        return summary+grid.manhattan(curr_list[-1], goal)

    def list_cost(self,grid: Grid, curr_list):
        summary = 0
        for elem in curr_list:
            summary+= grid.get(elem[0],elem[1]).cost
        return summary

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        lists: list[list[tuple[int, int]]] = [[start]]
        best_cost = {start: self.list_cost(grid, [start])}

        while lists and lists[0][-1] != goal:

            curr = lists.pop(0)

            tails = grid.neighbors4(curr[-1][0], curr[-1][1])

            tails = [t for t in tails if t.pos not in curr]

            for t in tails:
                new_path = curr + [t.pos]
                new_cost = self.list_cost(grid, new_path)

                if t.pos not in best_cost or new_cost < best_cost[t.pos]:
                    best_cost[t.pos] = new_cost
                    lists.append(new_path)

            lists.sort(key=lambda path: (self.list_cost_with_heuristic(grid, path, goal), len(path)))

        return Path(lists.pop(0))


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
