import numpy as np


def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((point1 - point2) ** 2))


def knn_predict(training_data, test_row, k):
    distances = [(train_row, euclidean_distance(test_row, train_row)) for train_row in training_data]
    distances.sort(key=lambda x: x[1])
    neighbors = [row[0][-1] for row in distances[:k]]
    positive_votes = neighbors.count(1)
    probability = positive_votes / k
    return 1 if probability >= 0.85 else 0


def knn_accuracy(training_data, testing_data, k):
    correct = 0
    for row in testing_data:
        prediction = knn_predict(training_data, row, k)
        if prediction == row[-1]:
            correct += 1
    return (correct / len(testing_data)) * 100
