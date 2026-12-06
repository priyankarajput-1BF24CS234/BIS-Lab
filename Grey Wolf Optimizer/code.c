
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# Step 1: Take dataset input
file = input("Enter CSV dataset filename: ")

data = pd.read_csv(file)

print("\nDataset:")
print(data.head())

print("\nAvailable columns:")
print(list(data.columns))

target = input("\nEnter target column name: ")

# Separate features and target
X = data.drop(columns=[target])
Y = data[target]

# Convert categorical features into numeric form
X = pd.get_dummies(X, drop_first=True)

# Handle missing values
X = X.fillna(X.median())

# Convert target labels into numbers
Y = pd.factorize(Y)[0]

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)


# Step 2: Initialize GWO parameters
n_features = X_train.shape[1]

n_wolves = int(input("\nEnter number of wolves: "))
iterations = int(input("Enter number of iterations: "))

# Feature selection parameters
a = 2

# Minimum number of selected features
if n_features < 1:
    raise ValueError("Dataset must contain at least one feature.")


# Step 3: Generate initial wolf population
# Each wolf represents a binary feature selection mask
wolves = np.random.randint(
    0, 2, (n_wolves, n_features)
)


# Step 4: Fitness function
def fitness(wolf):

    selected = np.where(wolf == 1)[0]

    # If no feature is selected, return poor fitness
    if len(selected) == 0:
        return 1.0

    # Train KNN using selected features
    model = KNeighborsClassifier(n_neighbors=3)

    model.fit(X_train[:, selected], Y_train)

    predictions = model.predict(X_test[:, selected])

    accuracy = accuracy_score(Y_test, predictions)

    # Fitness combines accuracy and feature count
    error = 1 - accuracy

    penalty = 0.01 * (len(selected) / n_features)

    return error + penalty


# Step 5: Initialize alpha, beta and delta wolves
alpha_pos = np.zeros(n_features)
beta_pos = np.zeros(n_features)
delta_pos = np.zeros(n_features)

alpha_score = float('inf')
beta_score = float('inf')
delta_score = float('inf')


# Step 6: GWO algorithm
for iteration in range(iterations):

    # Evaluate all wolves
    for i in range(n_wolves):

        score = fitness(wolves[i])

        # Update alpha
        if score < alpha_score:

            delta_score = beta_score
            delta_pos = beta_pos.copy()

            beta_score = alpha_score
            beta_pos = alpha_pos.copy()

            alpha_score = score
            alpha_pos = wolves[i].copy()

        # Update beta
        elif score < beta_score:

            delta_score = beta_score
            delta_pos = beta_pos.copy()

            beta_score = score
            beta_pos = wolves[i].copy()

        # Update delta
        elif score < delta_score:

            delta_score = score
            delta_pos = wolves[i].copy()

    # Reduce a from 2 to 0
    a = 2 - iteration * (2 / iterations)

    # Update positions of wolves
    for i in range(n_wolves):

        new_position = np.zeros(n_features)

        for j in range(n_features):

            # Alpha influence
            r1, r2 = np.random.random(2)
            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            D_alpha = abs(C1 * alpha_pos[j] - wolves[i][j])
            X1 = alpha_pos[j] - A1 * D_alpha

            # Beta influence
            r1, r2 = np.random.random(2)
            A2 = 2 * a * r1 - a
            C2 = 2 * r2

            D_beta = abs(C2 * beta_pos[j] - wolves[i][j])
            X2 = beta_pos[j] - A2 * D_beta

            # Delta influence
            r1, r2 = np.random.random(2)
            A3 = 2 * a * r1 - a
            C3 = 2 * r2

            D_delta = abs(C3 * delta_pos[j] - wolves[i][j])
            X3 = delta_pos[j] - A3 * D_delta

            # Average influence
            new_position[j] = (X1 + X2 + X3) / 3

        # Convert continuous position into binary feature selection
        probability = 1 / (1 + np.exp(-np.clip(new_position, -500, 500)))

        wolves[i] = (
            np.random.random(n_features) < probability
        ).astype(int)

    print(
        "Iteration:", iteration + 1,
        "Best Fitness:", round(alpha_score, 4)
    )


# Step 7: Display selected features
selected_features = np.where(alpha_pos == 1)[0]

print("\n========== GWO FEATURE SELECTION RESULT ==========")

if len(selected_features) > 0:

    feature_names = X_train.shape[1]

    print("Selected Features:")

    # Get transformed feature names
    all_features = X_train.shape[1]

    for index in selected_features:
        print("Feature", index + 1)

    print("Number of Selected Features:", len(selected_features))
    print("Best Fitness:", round(alpha_score, 4))

else:
    print("No features selected.")
