from concurrent.futures import ThreadPoolExecutor
# 4 Lanes at an Intersection: 0 = North, 1 = South, 2 = East, 3 = West
LANES = ["North", "South", "East ", "West "]
CYCLES = 4
# Step 1: Initial signal states (1 = GREEN, 0 = RED)
# North & South start GREEN; East & West start RED
G = [1, 1, 0, 0]
# Congestion pressure (number of waiting cars in each lane)
congestion = [2, 2, 5, 6]
# Regulatory Matrix W (4x4):
# +1 = Same direction (Green Wave), -1 = Crossing traffic (Repressor)
W = [
    [ 0, +1, -1, -1],  # North: boosted by South, blocked by East/West
    [+1,  0, -1, -1],  # South: boosted by North, blocked by East/West
    [-1, -1,  0, +1],  # East : blocked by North/South, boosted by West
    [-1, -1, +1,  0]   # West : blocked by North/South, boosted by East
]
def update_signal(i):
    """Steps 2, 3 & 4: Compute next light state for lane i in parallel."""
    # Sum regulatory signals from all other lanes (W_ij * G_j)
    reg_signal = sum(W[i][j] * G[j] for j in range(len(G)))
    # Add local car congestion pressure
    total_score = reg_signal + congestion[i]

    # Threshold rule: if score > 3, turn GREEN (1), else RED (0)
    return 1 if total_score > 3 else 0


def print_signals(cycle):
    print(f"--- Cycle {cycle} ---")
    for i, name in enumerate(LANES):
        light = "GREEN" if G[i] == 1 else "RED  "
        print(f"  {name}: {light} | Waiting Cars: {congestion[i]}")
    print()


# Run Parallel Traffic Simulation
print_signals(0)

with ThreadPoolExecutor() as executor:
    for cycle in range(1, CYCLES + 1):
        # Compute next state for all 4 traffic lights in parallel
        futures = [executor.submit(update_signal, i) for i in range(len(G))]

        # Step 5: Simultaneous barrier update
        G = [f.result() for f in futures]

        # Update car counts: GREEN lanes clear 3 cars; RED lanes gain 2 new cars
        for i in range(len(G)):
            if G[i] == 1:
                congestion[i] = max(0, congestion[i] - 3)
            else:
                congestion[i] += 2

        print_signals(cycle)
