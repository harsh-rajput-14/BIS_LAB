import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
# Fix random seed for consistent presentation
np.random.seed(42)
# ==========================================
# 1. SETUP ENVIRONMENT & FOOD SOURCE
# ==========================================
FOOD_LOCATION = np.array([7.0, 7.0])  # Food target (x, y)
def scent_distance(position):
    """
    Fitness Function: Distance to food.
    Lower score = closer to food (0.0 is exact match).
    """
    return np.linalg.norm(position - FOOD_LOCATION)
# ==========================================
# 2. PSO HYPERPARAMETERS
# ==========================================
NUM_ANTS = 25       # Swarm size (N)
ITERATIONS = 40     # Max steps (T_max)
W = 0.5             # Inertia (momentum)
C1 = 1.5            # Cognitive component (memory of personal best)
C2 = 1.5            # Social component (colony swarm intelligence)
# Field limits
X_MIN, X_MAX = -10.0, 10.0
V_MAX = 1.0
# ==========================================
# 3. INITIALIZE ANT COLONY
# ==========================================
# Random positions and initial walking velocities
positions = np.random.uniform(X_MIN, X_MAX, (NUM_ANTS, 2))
velocities = np.random.uniform(-V_MAX, V_MAX, (NUM_ANTS, 2))
# Initial personal best positions
pbest_positions = positions.copy()
pbest_scores = np.array([scent_distance(p) for p in positions])
# Initial global best position (colony knowledge)
gbest_idx = np.argmin(pbest_scores)
gbest_position = pbest_positions[gbest_idx].copy()
gbest_score = pbest_scores[gbest_idx]

# Track trajectory for visualization
history = [positions.copy()]

# ==========================================
# 4. PSO SIMULATION LOOP
# ==========================================
for t in range(ITERATIONS):
    for i in range(NUM_ANTS):
        r1, r2 = np.random.rand(), np.random.rand()
        # Velocity Update Formula
        cognitive = C1 * r1 * (pbest_positions[i] - positions[i])
        social = C2 * r2 * (gbest_position - positions[i])
        velocities[i] = W * velocities[i] + cognitive + social
        # Velocity Clamping (prevent ants from moving unrealistically fast)
        velocities[i] = np.clip(velocities[i], -V_MAX, V_MAX)
        # Position Update
        positions[i] += velocities[i]
        positions[i] = np.clip(positions[i], X_MIN, X_MAX)
        # Evaluate scent at new position
        score = scent_distance(positions[i])
        # Update Personal Best
        if score < pbest_scores[i]:
            pbest_scores[i] = score
            pbest_positions[i] = positions[i].copy()
            # Update Global Best (Colony Best)
            if score < gbest_score:
                gbest_score = score
                gbest_position = positions[i].copy()
    history.append(positions.copy())
print(f"Target Food Location: {FOOD_LOCATION}")
print(f"Colony Found Food At: {np.round(gbest_position, 4)}")
print(f"Final Distance Error: {gbest_score:.6f}")
