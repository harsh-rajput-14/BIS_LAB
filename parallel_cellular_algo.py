import random
from concurrent.futures import ThreadPoolExecutor
# States: 0 = Healthy (.), 1 = Sick (S), 2 = Recovered (R)
ROWS, COLS = 3, 3
GENERATIONS = 4
P_INFECT = 0.50   # 50% chance to catch cold from each sick neighbor
P_RECOVER = 0.30  # 30% chance to recover each day

# Step 1: Initialize 3x3 grid and put 1 Sick person right in the center (1, 1)
grid = [
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0]
]
def update_cell(r, c):
    """Steps 2, 3 & 4: Compute next state for cell (r, c)."""
    state = grid[r][c]

    if state == 0:  # Healthy -> check 8 neighbors
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc] == 1:
                    if random.random() < P_INFECT:
                        return 1  # Caught the cold!
        return 0
    elif state == 1:  # Sick -> chance to recover
        return 2 if random.random() < P_RECOVER else 1

    return 2  # Recovered -> stays recovered
def print_grid(day):
    symbols = {0: ".", 1: "S", 2: "R"}
    print(f"Day {day}:")
    for row in grid:
        print(" ".join(symbols[cell] for cell in row))
    print()
# Run Simulation
print_grid(0)
with ThreadPoolExecutor() as executor:
    for day in range(1, GENERATIONS + 1):
        # Submit all 9 cells in parallel (read-only from current 'grid')
        futures = [
            [executor.submit(update_cell, r, c) for c in range(COLS)]
            for r in range(ROWS)
        ]
        # Step 5: Barrier + simultaneous update into new 3x3 grid
        grid = [[futures[r][c].result() for c in range(COLS)] for r in range(ROWS)]
        print_grid(day)

