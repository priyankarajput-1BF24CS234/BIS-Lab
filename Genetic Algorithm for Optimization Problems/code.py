
import random
import math

# Step 1: Take locations as input
n = int(input("Enter number of delivery locations (excluding depot): "))

locations = {}

print("Enter coordinates of depot:")
x, y = map(float, input().split())
locations[0] = (x, y)

for i in range(1, n + 1):
    print(f"Enter coordinates of location {i}:")
    x, y = map(float, input().split())
    locations[i] = (x, y)


# Step 2: Initialize GA parameters
POPULATION_SIZE = 50
MUTATION_RATE = 0.1
GENERATIONS = 100


# Step 3: Calculate distance between two locations
def distance(city1, city2):
    x1, y1 = locations[city1]
    x2, y2 = locations[city2]

    return math.sqrt((x2-x1)**2 + (y2-y1)**2)


# Calculate total route distance
def route_distance(route):
    total = 0

    for i in range(len(route) - 1):
        total += distance(route[i], route[i+1])

    # Return to depot
    total += distance(route[-1], route[0])

    return total


# Step 4: Create initial population
def create_population():
    population = []

    for _ in range(POPULATION_SIZE):
        route = list(locations.keys())
        route.remove(0)

        random.shuffle(route)
        route = [0] + route

        population.append(route)

    return population


# Step 5: Evaluate fitness
def fitness(route):
    return 1 / route_distance(route)


# Step 6: Selection
def selection(population):
    candidates = random.sample(population, 3)

    return min(candidates, key=route_distance)


# Step 7: Crossover (Ordered Crossover)
def crossover(parent1, parent2):
    size = len(parent1)

    start, end = sorted(random.sample(range(1, size), 2))

    child = [None] * size
    child[0] = 0

    child[start:end] = parent1[start:end]

    remaining = [
        city for city in parent2[1:]
        if city not in child
    ]

    j = 0

    for i in range(1, size):
        if child[i] is None:
            child[i] = remaining[j]
            j += 1

    return child


# Step 8: Mutation (Swap Mutation)
def mutation(route):
    if random.random() < MUTATION_RATE:
        i, j = random.sample(range(1, len(route)), 2)
        route[i], route[j] = route[j], route[i]

    return route


# Step 9: Genetic Algorithm
def genetic_algorithm():

    population = create_population()

    best_route = None
    best_distance = float('inf')

    for generation in range(GENERATIONS):

        new_population = []

        for _ in range(POPULATION_SIZE):

            parent1 = selection(population)
            parent2 = selection(population)

            child = crossover(parent1, parent2)
            child = mutation(child)

            new_population.append(child)

        population = new_population

        current_best = min(population, key=route_distance)
        current_distance = route_distance(current_best)

        if current_distance < best_distance:
            best_distance = current_distance
            best_route = current_best.copy()

    return best_route, best_distance


# Step 10: Display result
if n >= 2:
    best_route, best_distance = genetic_algorithm()

    print("\nBest Route:", best_route + [0])
    print("Shortest Distance:", round(best_distance, 2))

    print("\nOptimized Vehicle Route:")
    print(" -> ".join(map(str, best_route + [0])))
else:
    print("Enter at least 2 delivery locations.")
