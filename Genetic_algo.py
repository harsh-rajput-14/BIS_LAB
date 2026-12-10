import pandas as pd
import numpy as np
np.random.seed(42)
df = pd.read_csv('CSK Sample.csv')
player_stats = df.groupby(['Player Name', 'Player Nationality']).agg({
    'Matches': 'sum',
    'Runs': 'sum',
    'Wickets': 'sum',
    'Catches': 'sum',
    'Stumping': 'sum',
    'Fours': 'sum',
    'Sixes': 'sum'
}).reset_index()
player_stats['Points'] = (
    player_stats['Runs'] * 1 +
    player_stats['Fours'] * 1 +
    player_stats['Sixes'] * 2 +
    player_stats['Wickets'] * 25 +
    player_stats['Catches'] * 8 +
    player_stats['Stumping'] * 12
)
player_stats = player_stats.sort_values(by='Points', ascending=False).reset_index(drop=True)
POP_SIZE = 50
GENERATIONS = 100
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.2
TEAM_SIZE = 11
MAX_OVERSEAS = 4
N = len(player_stats)
def fitness(chromosome):
    if chromosome.sum() != TEAM_SIZE:
        return 0
    selected = player_stats[chromosome == 1]
    overseas_count = (selected['Player Nationality'] != 'Indian').sum()
    if overseas_count > MAX_OVERSEAS:
        return 0
    wk_count = selected['Stumping'].sum() + (selected['Player Name'] == 'Sam Billings').sum()
    if wk_count == 0:
        return 0
    return selected['Points'].sum()
def create_valid_individual():
    while True:
        chrom = np.zeros(N, dtype=int)
        idx = np.random.choice(N, TEAM_SIZE, replace=False)
        chrom[idx] = 1
        if fitness(chrom) > 0:
            return chrom
population = [create_valid_individual() for _ in range(POP_SIZE)]
best_fit = 0
best_chrom = None
for g in range(GENERATIONS):
    scores = np.array([fitness(ind) for ind in population])
    max_idx = np.argmax(scores)
    if scores[max_idx] > best_fit:
        best_fit = scores[max_idx]
        best_chrom = population[max_idx].copy()
    new_pop = [population[max_idx].copy()]
    while len(new_pop) < POP_SIZE:
        i1, i2 = np.random.choice(POP_SIZE, 2, replace=False)
        p1 = population[i1] if scores[i1] >= scores[i2] else population[i2]
        i3, i4 = np.random.choice(POP_SIZE, 2, replace=False)
        p2 = population[i3] if scores[i3] >= scores[i4] else population[i4]
        if np.random.rand() < CROSSOVER_RATE:
            mask = np.random.rand(N) < 0.5
            child = np.where(mask, p1, p2)
        else:
            child = p1.copy()
        if np.random.rand() < MUTATION_RATE:
            ones = np.where(child == 1)[0]
            zeros = np.where(child == 0)[0]
            if len(ones) > 0 and len(zeros) > 0:
                child[np.random.choice(ones)] = 0
                child[np.random.choice(zeros)] = 1
        while child.sum() > TEAM_SIZE:
            ones = np.where(child == 1)[0]
            child[np.random.choice(ones)] = 0
        while child.sum() < TEAM_SIZE:
            zeros = np.where(child == 0)[0]
            child[np.random.choice(zeros)] = 1
        if fitness(child) > 0:
            new_pop.append(child)
        else:
            new_pop.append(p1.copy())
    population = new_pop
print(f"--- BEST TEAM TOTAL PERFORMANCE POINTS: {best_fit} ---\n")
print("SELECTED 11 PLAYERS:")
selected_df = player_stats[best_chrom == 1]
print(selected_df[['Player Name', 'Player Nationality', 'Matches', 'Runs', 'Wickets', 'Catches', 'Stumping', 'Points']].to_string(index=False))
print("\nEXCLUDED PLAYER:")
excluded_df = player_stats[best_chrom == 0]
print(excluded_df[['Player Name', 'Player Nationality', 'Points']].to_string(index=False))
