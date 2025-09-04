'''
    Anish Yalavarthi
    Pattern Recognition and Computer Vision
    CS 5330
'''

# import statements
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import time

# class definitions
class MyNetwork(nn.Module):
    def __init__(self, dropout_rate1=0.2, dropout_rate2=0.2):
        super(MyNetwork, self).__init__()
        # First convolutional layer: 1 input channel, 10 output channels, 5x5 kernel, padding=2
        self.first_conv_layer = nn.Conv2d(1, 10, kernel_size=5, padding=2)
        # Second convolutional layer: 10 input channels, 20 output channels, 5x5 kernel, padding=2
        self.second_conv_layer = nn.Conv2d(10, 20, kernel_size=5, padding=2)
        # Third convolutional layer: 20 input channels, 30 output channels, 3x3 kernel, padding=1
        self.third_conv_layer = nn.Conv2d(20, 30, kernel_size=3, padding=1)
        # Max pooling layer: 2x2 window
        self.max_pool_layer = nn.MaxPool2d(2, 2)
        # First dropout layer after conv layers
        self.dropout1 = nn.Dropout(dropout_rate1)
        # First fully connected layer: flattening to 50 nodes
        # After two poolings: 28x28 -> 14x14 -> 7x7; after third conv: 7x7
        self.first_dense_layer = nn.Linear(30 * 7 * 7, 50)
        # Second dropout layer after first dense layer
        self.dropout2 = nn.Dropout(dropout_rate2)
        # Second fully connected layer: 50 nodes to 10 output classes
        self.output_dense_layer = nn.Linear(50, 10)

    # Computes a forward pass for the network
    def forward(self, input_images):
        x = torch.relu(self.first_conv_layer(input_images))  # [batch, 10, 28, 28]
        x = self.max_pool_layer(x)  # [batch, 10, 14, 14]
        x = torch.relu(self.second_conv_layer(x))  # [batch, 20, 14, 14]
        x = self.max_pool_layer(x)  # [batch, 20, 7, 7]
        x = torch.relu(self.third_conv_layer(x))  # [batch, 30, 7, 7]
        x = self.dropout1(x)
        x = x.view(-1, 30 * 7 * 7)  # Flatten: 30 * 7 * 7 = 1470
        x = torch.relu(self.first_dense_layer(x))
        x = self.dropout2(x)
        x = self.output_dense_layer(x)
        return torch.log_softmax(x, dim=1)

# useful functions with a comment for each function

# Loads the Fashion MNIST dataset and returns train/test DataLoaders
def load_fashion_mnist_dataset():
    data_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))  # Fashion MNIST mean and std
    ])
    training_dataset = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=data_transforms)
    testing_dataset = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=data_transforms)
    training_data_loader = DataLoader(training_dataset, batch_size=64, shuffle=True)
    testing_data_loader = DataLoader(testing_dataset, batch_size=64, shuffle=False)
    return training_data_loader, testing_data_loader

# Trains the network for one epoch and returns the average loss
def train_network(model, training_data_loader, optimizer, loss_criterion, computing_device):
    model.train()
    total_epoch_loss = 0.0
    for batch_images, batch_labels in training_data_loader:
        batch_images, batch_labels = batch_images.to(computing_device), batch_labels.to(computing_device)
        optimizer.zero_grad()
        predicted_outputs = model(batch_images)
        current_loss = loss_criterion(predicted_outputs, batch_labels)
        current_loss.backward()
        optimizer.step()
        total_epoch_loss += current_loss.item()
    return total_epoch_loss / len(training_data_loader)

# Evaluates the network and returns accuracy percentage
def compute_accuracy(model, data_loader, computing_device):
    model.eval()
    correct_predictions = 0
    total_samples = 0
    with torch.no_grad():
        for batch_images, batch_labels in data_loader:
            batch_images, batch_labels = batch_images.to(computing_device), batch_labels.to(computing_device)
            predicted_outputs = model(batch_images)
            _, predicted_labels = torch.max(predicted_outputs.data, 1)
            total_samples += batch_labels.size(0)
            correct_predictions += (predicted_labels == batch_labels).sum().item()
    return 100 * correct_predictions / total_samples

# Plots training and testing accuracy over epochs for a single experiment
def plot_accuracy_curves(training_accuracies, testing_accuracies, total_epochs, experiment_name):
    epoch_numbers = range(1, total_epochs + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epoch_numbers, training_accuracies, label='Training Accuracy', color='blue', marker='o')
    plt.plot(epoch_numbers, testing_accuracies, label='Testing Accuracy', color='orange', marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title(f'Accuracy Over Epochs - {experiment_name}')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"accuracy_curves_{experiment_name}.png")
    plt.close()

# Runs an experiment with given dropout rates and returns accuracies and training time
def run_experiment(dropout_rate1, dropout_rate2, total_epochs, experiment_name, computing_device):
    print(f"\nRunning experiment: {experiment_name}")
    # Load dataset
    training_data_loader, testing_data_loader = load_fashion_mnist_dataset()
    
    # Initialize model, loss, and optimizer
    model = MyNetwork(dropout_rate1=dropout_rate1, dropout_rate2=dropout_rate2).to(computing_device)
    loss_criterion = nn.NLLLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    
    # Training loop
    training_accuracies = []
    testing_accuracies = []
    start_time = time.time()
    for epoch_number in range(total_epochs):
        epoch_loss = train_network(model, training_data_loader, optimizer, loss_criterion, computing_device)
        training_accuracy = compute_accuracy(model, training_data_loader, computing_device)
        testing_accuracy = compute_accuracy(model, testing_data_loader, computing_device)
        training_accuracies.append(training_accuracy)
        testing_accuracies.append(testing_accuracy)
        print(f"Epoch {epoch_number+1}/{total_epochs}:")
        print(f"  Train Loss: {epoch_loss:.4f}, Train Accuracy: {training_accuracy:.2f}%")
        print(f"  Test Accuracy: {testing_accuracy:.2f}%")
    training_time = time.time() - start_time
    
    # Plot accuracies
    plot_accuracy_curves(training_accuracies, testing_accuracies, total_epochs, experiment_name)
    
    return training_accuracies[-1], testing_accuracies[-1], training_time

# main function (yes, it needs a comment too)
# Runs experiments with different network configurations on Fashion MNIST
def main(command_line_args):
    if len(command_line_args) > 1:
        print("No command line arguments expected.")
        return

    computing_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {computing_device}")

    total_epochs = 5
    experiments = [
        ("Base_20_20", 0.20, 0.20),  # Base: 20% dropout for both layers
        ("HighDropout_40_40", 0.40, 0.40),  # Higher dropout: 40% for both layers
        ("MixedDropout_20_40", 0.20, 0.40),  # Mixed: 20% for first, 40% for second
    ]

    results = []
    for experiment_name, dropout_rate1, dropout_rate2 in experiments:
        train_acc, test_acc, train_time = run_experiment(
            dropout_rate1, dropout_rate2, total_epochs, experiment_name, computing_device
        )
        results.append((experiment_name, train_acc, test_acc, train_time))
        print(f"\nExperiment {experiment_name} Results:")
        print(f"  Final Train Accuracy: {train_acc:.2f}%")
        print(f"  Final Test Accuracy: {test_acc:.2f}%")
        print(f"  Training Time: {train_time:.2f} seconds")

    # Print summary
    print("\nSummary of Experiments:")
    for experiment_name, train_acc, test_acc, train_time in results:
        print(f"{experiment_name}: Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%, Time: {train_time:.2f}s")

if __name__ == "__main__":
    main(sys.argv)