
import numpy as np
import random
import math

# Step 1: Take city coordinates as input
n = int(input("Enter number of cities: "))

cities = []

for i in range(n):
    x, y = map(float, input(f"Enter coordinates of city {i}: ").split())
    cities.append((x, y))


# Step 2: Take ACO parameters as input
num_ants = int(input("\nEnter number of ants: "))
alpha = float(input("Enter alpha (pheromone importance): "))
beta = float(input("Enter beta (distance importance): "))
rho = float(input("Enter evaporation rate (0 to 1): "))
iterations = int(input("Enter number of iterations: "))

Q = 100
initial_pheromone = 1.0


# Step 3: Calculate distance matrix
distance = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        if i != j:
            x1, y1 = cities[i]
            x2, y2 = cities[j]

            distance[i][j] = math.sqrt(
                (x2 - x1)**2 + (y2 - y1)**2
            )


# Step 4: Initialize pheromone matrix
pheromone = np.ones((n, n)) * initial_pheromone

# Heuristic information (inverse of distance)
heuristic = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        if i != j:
            heuristic[i][j] = 1 / distance[i][j]


# Step 5: Initialize best solution
best_route = None
best_distance = float('inf')


# Step 6: ACO algorithm
for iteration in range(iterations):

    all_routes = []
    all_distances = []

    # Each ant constructs a route
    for ant in range(num_ants):

        start = random.randint(0, n - 1)

        route = [start]
        unvisited = list(range(n))
        unvisited.remove(start)

        # Visit all cities
        while unvisited:

            current = route[-1]

            probabilities = []

            for city in unvisited:

                value = (
                    pheromone[current][city] ** alpha
                    * heuristic[current][city] ** beta
                )

                probabilities.append(value)

            # Normalize probabilities
            total = sum(probabilities)

            probabilities = [
                p / total for p in probabilities
            ]

            # Select next city
            next_city = random.choices(
                unvisited,
                weights=probabilities,
                k=1
            )[0]

            route.append(next_city)
            unvisited.remove(next_city)

        # Return to starting city
        route.append(start)

        # Calculate total distance
        total_distance = 0

        for i in range(len(route) - 1):
            total_distance += distance[route[i]][route[i + 1]]

        all_routes.append(route)
        all_distances.append(total_distance)

        # Update best route
        if total_distance < best_distance:
            best_distance = total_distance
            best_route = route.copy()

    # Step 7: Pheromone evaporation
    pheromone = pheromone * (1 - rho)

    # Step 8: Pheromone deposit
    for route, dist in zip(all_routes, all_distances):

        deposit = Q / dist

        for i in range(len(route) - 1):

            city1 = route[i]
            city2 = route[i + 1]

            pheromone[city1][city2] += deposit
            pheromone[city2][city1] += deposit


# Step 9: Display best solution
print("\n========== ACO RESULT ==========")

print("Best Route:", best_route)
print("Shortest Distance:", round(best_distance, 2))

print("\nOptimized Route:")

print(" -> ".join(map(str, best_route)))
