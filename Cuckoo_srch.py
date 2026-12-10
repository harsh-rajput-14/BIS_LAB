import numpy as np
print("Harshanjal_1BF24CS116")
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
np.random.seed(5)
X, y = load_iris(return_X_y=True)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=14)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=14)
def fitness(k):
    k = int(np.clip(round(k), 1, 20))
    return KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).score(X_val, y_val)
N, T = 5, 10
w, c1, c2 = 0.5, 1.5, 1.5
pos = np.random.uniform(1, 20, N)
vel = np.zeros(N)
pbest_pos = pos.copy()
pbest_score = np.array([fitness(p) for p in pos])
gbest_pos = pbest_pos[np.argmax(pbest_score)]
gbest_score = np.max(pbest_score)
for _ in range(T):
    for i in range(N):
        r1, r2 = np.random.rand(), np.random.rand()
        vel[i] = w * vel[i] + c1 * r1 * (pbest_pos[i] - pos[i]) + c2 * r2 * (gbest_pos - pos[i])
        pos[i] = np.clip(pos[i] + vel[i], 1, 20)
        score = fitness(pos[i])
        if score > pbest_score[i]:
            pbest_score[i] = score
            pbest_pos[i] = pos[i]
            if score > gbest_score:
                gbest_score = score
                gbest_pos = pos[i]
best_k = int(round(gbest_pos))
test_acc = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train).score(X_test, y_test)
print(f"Best K value: {best_k}")
print(f"Validation accuracy: {gbest_score * 100:.2f}%")
print(f"Test Accuracy: {test_acc * 100:.0f}%")

