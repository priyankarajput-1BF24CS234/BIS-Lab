
import numpy as np
import random
import math

# Step 1: Take environment details as input

print("ROBOT PATH PLANNING USING CUCKOO SEARCH")

start = list(map(float, input("Enter start coordinates (x y): ").split()))

goal = list(map(float, input("Enter goal coordinates (x y): ").split()))

num_obstacles = int(input("Enter number of obstacles: "))

obstacles = []

for i in range(num_obstacles):
    x, y, radius = map(float, input(
        f"Enter obstacle {i+1} (x y radius): "
    ).split())

    obstacles.append((x, y, radius))


# Step 2: Take CS parameters as input

n_nests = int(input("Enter number of nests: "))
pa = float(input("Enter discovery probability (0 to 1): "))
iterations = int(input("Enter number of iterations: "))

# Number of intermediate points in each path
num_points = int(input("Enter number of intermediate path points: "))

# Search area
LOWER = 0
UPPER = 100

# Lévy flight parameters
beta = 1.5
alpha = 0.1


# Step 3: Generate a random path

def create_path():

    path = np.random.uniform(
        LOWER, UPPER, (num_points, 2)
    )

    return path


# Step 4: Calculate distance between two points

def distance(p1, p2):

    return np.linalg.norm(
        np.array(p1) - np.array(p2)
    )


# Step 5: Check collision with obstacles

def collision(p1, p2):

    for ox, oy, radius in obstacles:

        center = np.array([ox, oy])
        a = np.array(p1)
        b = np.array(p2)

        ab = b - a

        if np.dot(ab, ab) == 0:
            closest = a
        else:
            t = np.dot(center-a, ab) / np.dot(ab, ab)
            t = np.clip(t, 0, 1)
            closest = a + t * ab

        if distance(closest, center) <= radius:
            return True

    return False


# Step 6: Calculate path fitness

def fitness(path):

    full_path = [start] + list(path) + [goal]

    total_distance = 0
    penalty = 0

    for i in range(len(full_path)-1):

        p1 = full_path[i]
        p2 = full_path[i+1]

        total_distance += distance(p1, p2)

        if collision(p1, p2):
            penalty += 10000

    return total_distance + penalty


# Step 7: Generate Lévy flight

def levy_flight():

    sigma = (
        math.gamma(1 + beta) *
        math.sin(math.pi * beta / 2) /
        (
            math.gamma((1 + beta) / 2) *
            beta *
            2 ** ((beta - 1) / 2)
        )
    ) ** (1 / beta)

    u = np.random.normal(0, sigma, (num_points, 2))
    v = np.random.normal(0, 1, (num_points, 2))

    step = u / (np.abs(v) ** (1 / beta))

    return step


# Step 8: Initialize nests

nests = [create_path() for _ in range(n_nests)]

fitness_values = [fitness(nest) for nest in nests]

best_index = np.argmin(fitness_values)

best_nest = nests[best_index].copy()
best_fitness = fitness_values[best_index]


# Step 9: Cuckoo Search iterations

for iteration in range(iterations):

    for i in range(n_nests):

        # Generate new solution using Lévy flight
        new_nest = nests[i] + alpha * levy_flight()

        new_nest = np.clip(new_nest, LOWER, UPPER)

        new_fitness = fitness(new_nest)

        # Select a random nest
        j = random.randint(0, n_nests - 1)

        # Replace if new solution is better
        if new_fitness < fitness_values[j]:

            nests[j] = new_nest.copy()
            fitness_values[j] = new_fitness

    # Abandon worst nests
    num_abandon = max(1, int(pa * n_nests))

    worst_indices = np.argsort(fitness_values)[-num_abandon:]

    for idx in worst_indices:

        nests[idx] = create_path()
        fitness_values[idx] = fitness(nests[idx])

    # Update best solution
    best_index = np.argmin(fitness_values)

    if fitness_values[best_index] < best_fitness:

        best_fitness = fitness_values[best_index]
        best_nest = nests[best_index].copy()


# Step 10: Display result

print("\n========== ROBOT PATH RESULT ==========")

print("Start:", start)
print("Goal:", goal)

print("\nBest Path:")

print(start)

for point in best_nest:
    print(np.round(point, 2))

print(goal)

print("\nTotal Path Cost:", round(best_fitness, 2))

# Check whether the final path is collision-free
final_path = [start] + list(best_nest) + [goal]

safe = all(
    not collision(final_path[i], final_path[i+1])
    for i in range(len(final_path)-1)
)

if safe:
    print("Path Status: Collision Free")
else:
    print("Path Status: Collision Detected")
