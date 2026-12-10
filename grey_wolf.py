import numpy as np
np.random.seed(42)
print("Harshanjal_1BF24CS116")
crops = ['Rice', 'Wheat', 'Maize']
yields = np.array([[3, 2, 2], [2, 3, 2], [3, 2, 2]])
def fitness(pos):
    idx = np.clip(np.round(pos).astype(int), 0, 2)
    total = sum(yields[s, idx[s]] for s in range(3))
    if idx[0] != idx[1]: total += 1
    if idx[1] != idx[2]: total += 1
    return total
N, T, D = 10, 30, 3
wolves = np.random.uniform(0, 2, (N, D))
alpha_pos, alpha_score = np.zeros(D), -np.inf
beta_pos, beta_score = np.zeros(D), -np.inf
delta_pos, delta_score = np.zeros(D), -np.inf
for t in range(T):
    for i in range(N):
        wolves[i] = np.clip(wolves[i], 0, 2)
        score = fitness(wolves[i])
        if score > alpha_score:
            delta_score, delta_pos = beta_score, beta_pos.copy()
            beta_score, beta_pos = alpha_score, alpha_pos.copy()
            alpha_score, alpha_pos = score, wolves[i].copy()
        elif score > beta_score:
            delta_score, delta_pos = beta_score, beta_pos.copy()
            beta_score, beta_pos = score, wolves[i].copy()
        elif score > delta_score:
            delta_score, delta_pos = score, wolves[i].copy()
    a = 2 - t * (2 / T)
    for i in range(N):
        for d in range(D):
            r1, r2 = np.random.rand(), np.random.rand()
            A1, C1 = 2 * a * r1 - a, 2 * r2
            X1 = alpha_pos[d] - A1 * abs(C1 * alpha_pos[d] - wolves[i, d])
            r1, r2 = np.random.rand(), np.random.rand()
            A2, C2 = 2 * a * r1 - a, 2 * r2
            X2 = beta_pos[d] - A2 * abs(C2 * beta_pos[d] - wolves[i, d])
            r1, r2 = np.random.rand(), np.random.rand()
            A3, C3 = 2 * a * r1 - a, 2 * r2
            X3 = delta_pos[d] - A3 * abs(C3 * delta_pos[d] - wolves[i, d])
            wolves[i, d] = (X1 + X2 + X3) / 3
best = [crops[int(round(x))] for x in alpha_pos]
print("Best Crop rotation:")
print(f"S1: {best[0]}  S2: {best[1]}  S3: {best[2]}")
print("Total yield :", int(alpha_score))
