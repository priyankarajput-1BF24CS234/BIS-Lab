
import numpy as np

# Step 1: Take dataset input
n = int(input("Enter number of training samples: "))

X = []
Y = []

print("\nEnter input values (two inputs) and expected output:")

for i in range(n):
    a, b, y = map(float, input(f"Sample {i+1} (x1 x2 y): ").split())
    X.append([a, b])
    Y.append([y])

X = np.array(X)
Y = np.array(Y)


# Step 2: Take neural network structure
INPUTS = 2
HIDDEN = int(input("\nEnter number of hidden neurons: "))
OUTPUTS = 1

DIM = INPUTS * HIDDEN + HIDDEN + HIDDEN * OUTPUTS + OUTPUTS


# Step 3: Take PSO parameters
NUM_PARTICLES = int(input("Enter number of particles: "))
ITERATIONS = int(input("Enter number of iterations: "))

W = float(input("Enter inertia weight: "))
C1 = float(input("Enter cognitive coefficient: "))
C2 = float(input("Enter social coefficient: "))


# Sigmoid activation function
def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


# Step 4: Neural network prediction
def predict(position):

    idx = 0

    # Extract input-hidden weights
    w1 = position[idx:idx + INPUTS * HIDDEN].reshape(INPUTS, HIDDEN)
    idx += INPUTS * HIDDEN

    # Hidden layer biases
    b1 = position[idx:idx + HIDDEN]
    idx += HIDDEN

    # Extract hidden-output weights
    w2 = position[idx:idx + HIDDEN].reshape(HIDDEN, OUTPUTS)
    idx += HIDDEN

    # Output bias
    b2 = position[idx]

    # Forward propagation
    hidden = sigmoid(np.dot(X, w1) + b1)

    output = sigmoid(np.dot(hidden, w2) + b2)

    return output


# Step 5: Fitness function
def fitness(position):

    predictions = predict(position)

    error = np.mean((Y - predictions) ** 2)

    return error


# Step 6: Initialize particles
positions = np.random.uniform(-2, 2, (NUM_PARTICLES, DIM))

velocities = np.random.uniform(-1, 1, (NUM_PARTICLES, DIM))

personal_best = positions.copy()

personal_best_scores = np.array([
    fitness(p) for p in positions
])

# Find global best
best_index = np.argmin(personal_best_scores)

global_best = personal_best[best_index].copy()

global_best_score = personal_best_scores[best_index]


# Step 7: PSO iterations
for iteration in range(ITERATIONS):

    for i in range(NUM_PARTICLES):

        r1 = np.random.random(DIM)
        r2 = np.random.random(DIM)

        # Update velocity
        velocities[i] = (
            W * velocities[i]
            + C1 * r1 * (personal_best[i] - positions[i])
            + C2 * r2 * (global_best - positions[i])
        )

        # Update position
        positions[i] += velocities[i]

        # Calculate fitness
        score = fitness(positions[i])

        # Update personal best
        if score < personal_best_scores[i]:
            personal_best[i] = positions[i].copy()
            personal_best_scores[i] = score

        # Update global best
        if score < global_best_score:
            global_best = positions[i].copy()
            global_best_score = score


# Step 8: Display results
print("\n========== OPTIMIZATION RESULT ==========")

print("Best Error:", round(global_best_score, 6))

predictions = predict(global_best)

print("\nPredictions:")

for i in range(n):
    predicted_class = int(predictions[i][0] >= 0.5)

    print(
        "Input:", X[i],
        "| Expected:", Y[i][0],
        "| Predicted:", round(predictions[i][0], 4),
        "| Class:", predicted_class
    )
