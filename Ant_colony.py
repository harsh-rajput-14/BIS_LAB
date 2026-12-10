import numpy as np
names = ['A', 'B', 'C', 'D']
cities = np.array([[0,0], [2,6], [8,3], [6,8]])
N = len(cities)
dist = np.linalg.norm(cities[:, None] - cities[None, :], axis=-1)
np.fill_diagonal(dist, np.inf)
pheromone = np.ones((N, N))
n_ants, iterations = 10, 50
alpha, beta, decay = 1.0, 2.0, 0.5
best_route, best_dist = None, np.inf
for _ in range(iterations):
    routes, dists = [], []
    for _ in range(n_ants):
        route = [0]
        unvisited = list(range(1, N))
        while unvisited:
            curr = route[-1]
            probs = (pheromone[curr, unvisited] ** alpha) * ((1.0 / dist[curr, unvisited]) ** beta)
            probs /= probs.sum()
            next_city = np.random.choice(unvisited, p=probs)
            route.append(next_city)
            unvisited.remove(next_city)
        route.append(0)
        d = sum(dist[route[i], route[i+1]] for i in range(N))
        routes.append(route)
        dists.append(d)
        if d < best_dist:
            best_dist, best_route = d, route
    pheromone *= (1 - decay)
    for route, d in zip(routes, dists):
        for i in range(N):
            pheromone[route[i], route[i+1]] += 1.0 / d
print("Best Route:", [names[i] for i in best_route])
print("Best Distance:", round(best_dist, 2))
