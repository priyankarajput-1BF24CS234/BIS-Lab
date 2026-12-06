
import random

# Function to calculate fitness
def fitness(chromosome, weights, profits, capacity):
    total_weight = 0
    total_profit = 0

    for i in range(len(chromosome)):
        if chromosome[i] == 1:
            total_weight += weights[i]
            total_profit += profits[i]

    # Invalid solution if capacity is exceeded
    if total_weight > capacity:
        return 0

    return total_profit


# Gene Expression
def gene_expression(chromosome, weights, profits, capacity):
    total_weight = 0
    total_profit = 0
    selected_items = []

    for i in range(len(chromosome)):
        if chromosome[i] == 1:
            total_weight += weights[i]
            total_profit += profits[i]
            selected_items.append(i + 1)

    if total_weight > capacity:
        return [], 0, 0

    return selected_items, total_weight, total_profit


# User input
n = int(input("Enter number of items: "))

weights = []
profits = []

for i in range(n):
    w = int(input(f"Enter weight of item {i+1}: "))
    p = int(input(f"Enter profit of item {i+1}: "))
    weights.append(w)
    profits.append(p)

capacity = int(input("Enter knapsack capacity: "))

population_size = int(input("Enter population size: "))
generations = int(input("Enter number of generations: "))
mutation_rate = float(input("Enter mutation rate (0 to 1): "))
crossover_rate = float(input("Enter crossover rate (0 to 1): "))


# Initialize population
population = []

for i in range(population_size):
    chromosome = [random.randint(0, 1) for j in range(n)]
    population.append(chromosome)


best_chromosome = None
best_fitness = 0


# Evolution process
for generation in range(generations):

    # Evaluate fitness
    scores = []

    for chromosome in population:
        score = fitness(chromosome, weights, profits, capacity)
        scores.append(score)

        if score > best_fitness:
            best_fitness = score
            best_chromosome = chromosome.copy()

    # Selection: choose the two fittest chromosomes
    sorted_population = sorted(
        population,
        key=lambda x: fitness(x, weights, profits, capacity),
        reverse=True
    )

    new_population = []

    # Elitism: preserve the best chromosome
    new_population.append(sorted_population[0].copy())

    # Create offspring
    while len(new_population) < population_size:

        parent1 = random.choice(sorted_population[:max(1, population_size // 2)])
        parent2 = random.choice(sorted_population[:max(1, population_size // 2)])

        child1 = parent1.copy()
        child2 = parent2.copy()

        # Crossover
        if n > 1 and random.random() < crossover_rate:
            point = random.randint(1, n - 1)

            child1 = parent1[:point] + parent2[point:]
            child2 = parent2[:point] + parent1[point:]

        # Mutation
        for i in range(n):
            if random.random() < mutation_rate:
                child1[i] = 1 - child1[i]

            if random.random() < mutation_rate:
                child2[i] = 1 - child2[i]

        new_population.append(child1)

        if len(new_population) < population_size:
            new_population.append(child2)

    population = new_population


# Output best solution
selected, total_weight, total_profit = gene_expression(
    best_chromosome, weights, profits, capacity
)

print("\nBest Solution")
print("Chromosome:", best_chromosome)
print("Selected Items:", selected)
print("Total Weight:", total_weight)
print("Total Profit:", total_profit)
