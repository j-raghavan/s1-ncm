"""Generate Sudoku puzzle/solution pairs in NCM's token layout.

Token vocabulary (SudokuTokenizer): blank=0, digits 1-9, row-separator=10, BOS=11.
Solution: 9 rows of 9 digits joined by separators, no BOS, length 89.
Puzzle:   BOS, then the board with blanks for removed cells, trailing BOS, length 91.
Difficulty is the number of given clues: 40 easy, 35 medium, 30 hard.
"""
from __future__ import annotations

import random

SEP, BOS = 10, 11
CLUES = {"easy": 40, "medium": 35, "hard": 30}


def _full_grid(rng: random.Random) -> list[list[int]]:
    """A valid solved grid from the canonical pattern with random symmetry-preserving shuffles."""
    base = 3

    def pattern(r, c):
        return (base * (r % base) + r // base + c) % (base * base)

    rows = [g * base + r for g in rng.sample(range(base), base) for r in rng.sample(range(base), base)]
    cols = [g * base + c for g in rng.sample(range(base), base) for c in rng.sample(range(base), base)]
    nums = rng.sample(range(1, base * base + 1), base * base)
    return [[nums[pattern(r, c)] for c in cols] for r in rows]


def solution_ids(grid: list[list[int]]) -> list[int]:
    ids: list[int] = []
    for r, row in enumerate(grid):
        ids.extend(row)
        if r < 8:
            ids.append(SEP)
    return ids  # length 89


def puzzle_ids(grid: list[list[int]], clues: int, rng: random.Random) -> list[int]:
    keep = set(rng.sample(range(81), clues))
    ids = [BOS]
    for r in range(9):
        for c in range(9):
            cell = r * 9 + c
            ids.append(grid[r][c] if cell in keep else 0)
        if r < 8:
            ids.append(SEP)
    ids.append(BOS)
    return ids  # length 91


def make_dataset(n: int, difficulty: str, seed: int = 0) -> tuple[list[list[int]], list[list[int]]]:
    rng = random.Random(seed)
    clues = CLUES[difficulty]
    puzzles, solutions = [], []
    for _ in range(n):
        grid = _full_grid(rng)
        solutions.append(solution_ids(grid))
        puzzles.append(puzzle_ids(grid, clues, rng))
    return puzzles, solutions


if __name__ == "__main__":
    p, s = make_dataset(3, "hard", seed=1)
    assert all(len(x) == 91 for x in p) and all(len(x) == 89 for x in s)
    assert all(sum(1 for t in pz if t not in (0, SEP, BOS)) == 30 for pz in p)
    print("ok", len(p), "puzzles; lens", len(p[0]), len(s[0]))
