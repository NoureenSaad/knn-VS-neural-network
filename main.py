import tkinter as tk
from tkinter import filedialog, messagebox, ttk, font
import random
import pandas as pd
from knn import knn_accuracy, knn_predict
from neural_network import test_neural_network, train_neural_network
from sklearn.preprocessing import StandardScaler


def choose_file():
    path = filedialog.askopenfilename()
    file_entry.delete(0, tk.END)
    file_entry.insert(0, path)


def load_data(file_path, percentage):
    try:
        # read the file
        df = pd.read_csv(file_path)

        # transform all the data to lowercase
        df = df.applymap(lambda x: str(x).lower() if isinstance(x, str) else x)

        # change the categorical data to numeric data
        replace_map = {
            'yes': 1, 'no': 0,
            'ckd': 1, 'notckd': 0,
            'present': 1, 'notpresent': 0,
            'good': 1, 'poor': 0,
            'normal': 1, 'abnormal': 0,
            'nan': pd.NA, '?': pd.NA
        }
        df = df.replace(replace_map)
        df = df.apply(pd.to_numeric, errors='coerce')

        # fill the missed data with the median
        df = df.fillna(df.median(numeric_only=True))

        # use the wanted percentage only
        num_rows = int(len(df) * (percentage / 100))
        df = df.iloc[:num_rows]

        # scaling data to be between 0 and 1
        scaler = StandardScaler()
        input_data = df.iloc[:, :-1]
        target_data = df.iloc[:, -1]
        input_scaled = scaler.fit_transform(input_data)
        df_scaled = pd.DataFrame(input_scaled, columns=input_data.columns)
        df_scaled["target"] = target_data.values

        data = df_scaled.to_numpy()
        # shuffle the data because it's sorted
        random.shuffle(data)
        return data

    except Exception as e:
        messagebox.showerror("Error", str(e))
        return []


def run_classifiers():
    file_path = file_entry.get()
    if not file_path:
        messagebox.showerror("Error", "Please choose a file.")
        return

    try:
        percentage = float(percent_entry.get())
        if not (0 < percentage <= 100):
            raise ValueError("Percentage must be between 0 and 100.")
        k = int(k_entry.get())
        hidden_size = int(hidden_layer_entry.get())
    except:
        messagebox.showerror("Error", "Invalid percentage input.")
        return

    data = load_data(file_path, percentage)

    # split data to 75% train data and 25% test data
    split_index = int(0.75 * len(data))
    train_data = data[:split_index]
    test_data = data[split_index:]

    train_inputs = [row[:-1] for row in train_data]
    train_targets = [row[-1] for row in train_data]
    test_inputs = [row[:-1] for row in test_data]
    test_targets = [row[-1] for row in test_data]

    input_size = len(train_inputs[0])
    output_size = 1

    hidden_weights, output_weights, hidden_biases, output_biases = train_neural_network(
        train_inputs, train_targets, input_size, hidden_size, output_size
    )

    nn_predictions = test_neural_network(test_inputs, hidden_weights, output_weights, hidden_biases, output_biases)
    nn_correct = sum(1 for i in range(len(nn_predictions)) if nn_predictions[i][0] == test_targets[i])
    nn_accuracy = (nn_correct / len(test_data)) * 100

    knn_acc = knn_accuracy(train_data, test_data, k)
    knn_predictions = [knn_predict(train_data, row, k) for row in test_data]

    results_text = f"KNN Accuracy: {knn_acc:.2f}%\n"
    results_text += f"Neural Network Accuracy: {nn_accuracy:.2f}%\n\n"
    results_text += f"{'KNN performed better.' if knn_acc > nn_accuracy else 'Neural Network performed better.'}\n\n"

    results_text += "Predicted Class Labels (KNN vs Neural Network):\n"
    for i in range(min(10, len(test_data))):  # Show only first 10
        results_text += f"Record {i + 1}: KNN = {knn_predictions[i]}, NN = {nn_predictions[i][0]}\n"

    results_box.configure(state='normal')
    results_box.delete("1.0", tk.END)
    results_box.insert(tk.END, results_text)
    results_box.configure(state='disabled')


root = tk.Tk()
root.title("Kidney Disease Classifier")
root.geometry("750x600")
root.minsize(750, 600)

main_font = font.Font(family="Segoe UI", size=10)
title_font = font.Font(family="Segoe UI", size=14, weight="bold")

# Main frame
frame = ttk.Frame(root, padding=20)
frame.pack(fill=tk.BOTH, expand=True)

# Title
tk.Label(frame, text="Kidney Disease Classifier", font=title_font).grid(row=0, column=0, columnspan=3, pady=10)

# File picker
tk.Label(frame, text="Choose CSV File:", font=main_font).grid(row=1, column=0, sticky='e', pady=5)
file_entry = ttk.Entry(frame, width=50)
file_entry.grid(row=1, column=1, sticky='we', padx=5)
ttk.Button(frame, text="Browse", command=choose_file).grid(row=1, column=2)

# Inputs
inputs = [
    ("Data Usage (%)", "percent_entry"),
    ("K for KNN", "k_entry"),
    ("NN Hidden Layer Size", "hidden_layer_entry"),
]
entries = {}
for i, (label, key) in enumerate(inputs, start=2):
    tk.Label(frame, text=label, font=main_font).grid(row=i, column=0, sticky='e', pady=5)
    entry = ttk.Entry(frame, width=10)
    entry.grid(row=i, column=1, sticky='w')
    entries[key] = entry

percent_entry = entries["percent_entry"]
k_entry = entries["k_entry"]
hidden_layer_entry = entries["hidden_layer_entry"]

# Run button
ttk.Button(frame, text="Run Both Classifiers", command=run_classifiers).grid(
    row=5, column=0, columnspan=3, pady=15
)

# Results label
tk.Label(frame, text="Results:", font=main_font).grid(row=6, column=0, sticky="nw", pady=(5, 0))

# Scrollable Results
results_frame = ttk.Frame(frame)
results_frame.grid(row=7, column=0, columnspan=3, sticky="nsew")
frame.rowconfigure(7, weight=1)
frame.columnconfigure(1, weight=1)

results_box = tk.Text(results_frame, height=15, wrap=tk.WORD, state='disabled', font=("Courier", 10))
scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=results_box.yview)
results_box.configure(yscrollcommand=scrollbar.set)
results_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

root.mainloop()
