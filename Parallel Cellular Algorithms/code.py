import random

N = int(input("Enter matrix size: "))
T = int(input("Enter number of iterations: "))

# Create noisy image matrix
matrix = [[random.randint(0, 255) for j in range(N)] for i in range(N)]

print("\nOriginal Noisy Matrix:")
for row in matrix:
    print(row)

def fitness(x, avg):
    return (x - avg) ** 2

for t in range(T):
    new_matrix = [row[:] for row in matrix]

    for i in range(N):
        for j in range(N):
            neighbors = []

            if i > 0:
                neighbors.append(matrix[i-1][j])
            if i < N-1:
                neighbors.append(matrix[i+1][j])
            if j > 0:
                neighbors.append(matrix[i][j-1])
            if j < N-1:
                neighbors.append(matrix[i][j+1])

            avg = sum(neighbors) / len(neighbors)

            if fitness(avg, avg) < fitness(matrix[i][j], avg):
                new_matrix[i][j] = round(avg)

    matrix = new_matrix

print("\nDenoised Matrix:")
for row in matrix:
    print(row)
