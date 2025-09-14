import random
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def sigmoid_derivative(x):
    return x * (1 - x)


# initialize random weights between -1 and 1
def initialize_weights(input_size, output_size):
    return [[random.uniform(-1, 1) for _ in range(input_size)] for _ in range(output_size)]


# initialize random biases between 0 and 1
def initialize_biases(size):
    return [random.uniform(0, 1) for _ in range(size)]


def forward_layer(inputs, weights, biases):
    outputs = []
    for i in range(len(weights)):
        # weighted sum (net input) = (input(i) * weight(i)) + bias
        weighted_sum = sum(inputs[j] * weights[i][j] for j in range(len(inputs))) + biases[i]
        # apply sigmoid activation to calculate the net output
        outputs.append(sigmoid(weighted_sum))
    return outputs


def train_neural_network(train_inputs, train_targets, input_size, hidden_size, output_size, epochs=1000, learning_rate=0.01):
    hidden_weights = initialize_weights(input_size, hidden_size)
    output_weights = initialize_weights(hidden_size, output_size)
    hidden_biases = initialize_biases(hidden_size)
    output_biases = initialize_biases(output_size)

    for epoch in range(epochs):
        total_error = 0
        for i in range(len(train_inputs)):
            input_vec = train_inputs[i]
            target = [train_targets[i]]

            hidden_output = forward_layer(input_vec, hidden_weights, hidden_biases)
            final_output = forward_layer(hidden_output, output_weights, output_biases)

            # calculate output layer error using sigmoid derivative
            output_errors = [(target[j] - final_output[j]) * sigmoid_derivative(final_output[j]) for j in range(output_size)]

            hidden_errors = [0] * hidden_size
            for m in range(hidden_size):
                # sum the contribution of output layer error to each hidden neuron
                error = sum(output_errors[n] * output_weights[n][m] for n in range(output_size))
                hidden_errors[m] = error * sigmoid_derivative(hidden_output[m])

            # update output weights and biases using output errors
            for o in range(output_size):
                for h in range(hidden_size):
                    output_weights[o][h] += learning_rate * output_errors[o] * hidden_output[h]
                output_biases[o] += learning_rate * output_errors[o]

            # update hidden weights and biases using hidden errors
            for m in range(hidden_size):
                for j in range(input_size):
                    hidden_weights[m][j] += learning_rate * hidden_errors[m] * input_vec[j]
                hidden_biases[m] += learning_rate * hidden_errors[m]

            total_error += sum((target[j] - final_output[j]) ** 2 for j in range(output_size))

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Error: {total_error:.4f}")

    return hidden_weights, output_weights, hidden_biases, output_biases


def test_neural_network(test_inputs, hidden_weights, output_weights, hidden_biases, output_biases):
    results = []
    for input_vec in test_inputs:
        hidden_output = forward_layer(input_vec, hidden_weights, hidden_biases)
        final_output = forward_layer(hidden_output, output_weights, output_biases)
        # threshold = 0.5
        predicted = 1 if final_output[0] >= 0.85 else 0
        results.append([predicted])
    return results
