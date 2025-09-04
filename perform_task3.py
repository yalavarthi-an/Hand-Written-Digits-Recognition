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
import os
from PIL import Image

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
        # Second fully connected layer: 50 nodes to 10 output classes (will be replaced)
        self.output_dense_layer = nn.Linear(50, 10)

    # Computes a forward pass for the network
    def forward(self, input_images):
        layer_output = self.max_pool_layer(torch.relu(self.first_conv_layer(input_images)))
        layer_output = self.dropout_layer(self.max_pool_layer(torch.relu(self.second_conv_layer(layer_output))))
        layer_output = layer_output.view(-1, 20 * 4 * 4)  # Flatten
        layer_output = torch.relu(self.first_dense_layer(layer_output))
        layer_output = self.output_dense_layer(layer_output)
        return torch.log_softmax(layer_output, dim=1)

# Greek data set transform
class GreekTransform:
    def __init__(self):
        pass

    def __call__(self, x):
        x = torchvision.transforms.functional.rgb_to_grayscale(x)
        x = torchvision.transforms.functional.affine(x, 0, (0,0), 36/128, 0)
        x = torchvision.transforms.functional.center_crop(x, (28, 28))
        return torchvision.transforms.functional.invert(x)

# useful functions with a comment for each function

# Loads the Greek letters dataset and returns the DataLoader
def load_greek_dataset(training_set_path):
    greek_train = torch.utils.data.DataLoader(
        torchvision.datasets.ImageFolder(training_set_path,
                                         transform=torchvision.transforms.Compose([
                                             torchvision.transforms.ToTensor(),
                                             GreekTransform(),
                                             torchvision.transforms.Normalize((0.1307,), (0.3081,))
                                         ])),
        batch_size=5,
        shuffle=True
    )
    return greek_train

# Loads the trained MNIST model from a file
def load_trained_model(model_file_path, computing_device):
    model = MyNetwork().to(computing_device)
    model.load_state_dict(torch.load(model_file_path))
    return model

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

# Plots training loss over epochs
def plot_training_loss(losses, total_epochs):
    epoch_numbers = range(1, total_epochs + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epoch_numbers, losses, label='Training Loss', color='blue', marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Over Epochs')
    plt.grid(True)
    plt.savefig("greek_training_loss.png")
    plt.close()

# Loads and preprocesses a handwritten Greek letter image
def load_handwritten_greek_letter(image_path, computing_device):
    image = Image.open(image_path).convert('RGB')  # Ensure RGB for GreekTransform
    transform = transforms.Compose([
        transforms.ToTensor(),
        GreekTransform(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    image_tensor = transform(image).to(computing_device)
    return image_tensor

# Tests the model on handwritten Greek letters and plots results
def test_handwritten_greek_letters(model, computing_device):
    letter_names = ['alpha', 'beta', 'gamma']
    figure, subplot_axes = plt.subplots(1, 3, figsize=(9, 3))
    predictions = []
    with torch.no_grad():
        for letter_index, letter_name in enumerate(letter_names):
            image_path = os.path.join("handwritten_greek", f"{letter_name}.jpg")
            if not os.path.exists(image_path):
                print(f"Warning: Image '{image_path}' not found. Skipping.")
                continue
            image_tensor = load_handwritten_greek_letter(image_path, computing_device)
            image_tensor_batch = image_tensor.unsqueeze(0)  # Add batch dimension
            predicted_outputs = model(image_tensor_batch)
            predicted_label = torch.argmax(predicted_outputs, dim=1).item()
            predictions.append((letter_name, letter_names[predicted_label]))

            # Plot the letter
            subplot_axes[letter_index].imshow(image_tensor.squeeze().cpu(), cmap='gray')
            subplot_axes[letter_index].set_title(f"True: {letter_name}\nPred: {letter_names[predicted_label]}")
            subplot_axes[letter_index].axis('off')

    plt.tight_layout()
    plt.savefig("handwritten_greek_predictions.png")
    plt.close()
    return predictions

# main function (yes, it needs a comment too)
# Loads the MNIST model, modifies it for Greek letters, trains, and tests on handwritten letters
def main(command_line_args):
    if len(command_line_args) > 1:
        print("No command line arguments expected.")
        return

    # Set computation device
    computing_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {computing_device}")

    # Load the trained MNIST model
    model_file_path = "mnist_model.pth"
    try:
        greek_model = load_trained_model(model_file_path, computing_device)
    except FileNotFoundError:
        print(f"Error: Model file '{model_file_path}' not found. Please run Task 1e first.")
        return

    # Freeze all network weights
    for param in greek_model.parameters():
        param.requires_grad = False

    # Replace the last layer (output_dense_layer) with a new Linear layer for 3 classes
    greek_model.output_dense_layer = nn.Linear(50, 3)  # 3 classes: alpha, beta, gamma
    greek_model = greek_model.to(computing_device)

    # Print the modified model structure
    print("\nModified model structure:")
    print(greek_model)

    # Load the Greek letters dataset
    training_set_path = "C:/Users/Anish Yalavarthi/OneDrive/Desktop/NEU/PRCV/Project5/Greek_letter"  # Path to folder with alpha, beta, gamma subfolders
    if not os.path.exists(training_set_path):
        print(f"Error: Training set path '{training_set_path}' not found. Please add the Greek letters dataset.")
        return
    greek_train_loader = load_greek_dataset(training_set_path)
    print(f"Greek training set size: {len(greek_train_loader.dataset)}")

    # Train the modified model
    loss_criterion = nn.NLLLoss()
    optimizer = optim.SGD(greek_model.parameters(), lr=0.01, momentum=0.9)
    total_epochs = 10  # Start with 10 epochs to determine reasonable convergence
    training_losses = []
    for epoch_number in range(total_epochs):
        epoch_loss = train_network(greek_model, greek_train_loader, optimizer, loss_criterion, computing_device)
        training_accuracy = compute_accuracy(greek_model, greek_train_loader, computing_device)
        training_losses.append(epoch_loss)
        print(f"Epoch {epoch_number+1}/{total_epochs}:")
        print(f"  Train Loss: {epoch_loss:.4f}, Train Accuracy: {training_accuracy:.2f}%")

    # Plot training loss
    plot_training_loss(training_losses, total_epochs)
    print("Training loss plotted and saved to 'greek_training_loss.png'")

    # Test on handwritten Greek letters
    print("\nTesting on handwritten Greek letters:")
    predictions = test_handwritten_greek_letters(greek_model, computing_device)
    if predictions:
        print("Handwritten Greek letter predictions (True Letter, Predicted Letter):")
        for true_letter, predicted_letter in predictions:
            print(f"Letter {true_letter}: Predicted as {predicted_letter}")
        print("Plotted handwritten Greek letter predictions and saved to 'handwritten_greek_predictions.png'")

if __name__ == "__main__":
    main(sys.argv)