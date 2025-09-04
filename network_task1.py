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

# class definitions
class MyNetwork(nn.Module):
    def __init__(self):
        super(MyNetwork, self).__init__()
        # First convolutional layer: 1 input channel (grayscale), 10 output channels, 5x5 kernel
        self.first_conv_layer = nn.Conv2d(1, 10, kernel_size=5)
        # Max pooling layer: 2x2 window (shared for both pooling steps)
        self.max_pool_layer = nn.MaxPool2d(2, 2)
        # Second convolutional layer: 10 input channels, 20 output channels, 5x5 kernel
        self.second_conv_layer = nn.Conv2d(10, 20, kernel_size=5)
        # Dropout layer with 25% dropout rate
        self.dropout_layer = nn.Dropout(0.25)
        # First fully connected layer: flattening to 50 nodes
        self.first_dense_layer = nn.Linear(20 * 4 * 4, 50)  # After pooling twice, 28x28 -> 4x4
        # Second fully connected layer: 50 nodes to 10 output classes
        self.output_dense_layer = nn.Linear(50, 10)

    # Computes a forward pass for the network
    # Applies convolution, pooling, dropout, and fully connected layers with activations
    def forward(self, input_images):
        layer_output = self.max_pool_layer(torch.relu(self.first_conv_layer(input_images)))
        layer_output = self.dropout_layer(self.max_pool_layer(torch.relu(self.second_conv_layer(layer_output))))
        layer_output = layer_output.view(-1, 20 * 4 * 4)  # Flatten
        layer_output = torch.relu(self.first_dense_layer(layer_output))
        layer_output = self.output_dense_layer(layer_output)
        return torch.log_softmax(layer_output, dim=1)

# useful functions with a comment for each function

# Loads the MNIST dataset and returns train/test DataLoaders and test dataset
def load_mnist_dataset():
    data_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean and std
    ])
    training_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=data_transforms)
    testing_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=data_transforms)
    training_data_loader = DataLoader(training_dataset, batch_size=64, shuffle=True)
    testing_data_loader = DataLoader(testing_dataset, batch_size=64, shuffle=False)
    return training_data_loader, testing_data_loader, testing_dataset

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

# Plots the first six digits from the test dataset in a 2x3 grid
def plot_first_six_test_digits(testing_dataset):
    figure, subplot_axes = plt.subplots(2, 3, figsize=(8, 5))
    for digit_index in range(6):
        digit_image, digit_label = testing_dataset[digit_index]
        row_index, col_index = divmod(digit_index, 3)
        subplot_axes[row_index, col_index].imshow(digit_image.squeeze(), cmap='gray')
        subplot_axes[row_index, col_index].set_title(f"Label: {digit_label}")
        subplot_axes[row_index, col_index].axis('off')
    plt.tight_layout()
    plt.savefig("first_six_test_digits.png")
    plt.close()

# Plots training and testing accuracy over epochs
def plot_accuracy_curves(training_accuracies, testing_accuracies, total_epochs):
    epoch_numbers = range(1, total_epochs + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epoch_numbers, training_accuracies, label='Training Accuracy', color='blue', marker='o')
    plt.plot(epoch_numbers, testing_accuracies, label='Testing Accuracy', color='orange', marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Testing Accuracy Over Epochs')
    plt.legend()
    plt.grid(True)
    plt.savefig("accuracy_curves.png")
    plt.close()

# main function
# Loads MNIST data, plots first six test digits, trains a CNN, plots accuracy, and saves the model
def main(command_line_args):
    if len(command_line_args) > 1:
        print("No command line arguments expected.")
        return

    computing_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {computing_device}")

    # Load MNIST dataset
    training_data_loader, testing_data_loader, testing_dataset = load_mnist_dataset()

    # Plot the first six digits
    plot_first_six_test_digits(testing_dataset)
    print("Plotted first six digits from test set and saved to 'first_six_test_digits.png'")

    # Initialize the network, loss function, and optimizer
    digit_model = MyNetwork().to(computing_device)
    loss_criterion = nn.NLLLoss()
    model_optimizer = optim.SGD(digit_model.parameters(), lr=0.01, momentum=0.9)

    # Train the model and collect accuracies
    total_epochs = 5
    training_accuracies = []
    testing_accuracies = []
    for epoch_number in range(total_epochs):
        epoch_loss = train_network(digit_model, training_data_loader, model_optimizer, loss_criterion, computing_device)
        training_accuracy = compute_accuracy(digit_model, training_data_loader, computing_device)
        testing_accuracy = compute_accuracy(digit_model, testing_data_loader, computing_device)
        training_accuracies.append(training_accuracy)
        testing_accuracies.append(testing_accuracy)
        print(f"Epoch {epoch_number+1}/{total_epochs}:")
        print(f"  Train Loss: {epoch_loss:.4f}, Train Accuracy: {training_accuracy:.2f}%")
        print(f"  Test Accuracy: {testing_accuracy:.2f}%")

    # Plot accuracy curves
    plot_accuracy_curves(training_accuracies, testing_accuracies, total_epochs)
    print("Accuracy curves plotted and saved to 'accuracy_curves.png'")

    # Save the trained network to a file
    model_file_path = "mnist_model.pth"
    torch.save(digit_model.state_dict(), model_file_path)
    print(f"Model saved to '{model_file_path}'")

if __name__ == "__main__":
    main(sys.argv)