'''
    Anish Yalavarthi  
    Pattern Recognition and Computer Vision  
    CS 5330  

    Extension Task: Image classification on CIFAR-10 using a deep CNN.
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
class CIFARClassifier(nn.Module):
    """
    CNN designed for RGB images from CIFAR-10 dataset
    """
    def __init__(self):
        super(CIFARClassifier, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = self.dropout(x)
        x = x.view(-1, 128 * 4 * 4)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return torch.log_softmax(x, dim=1)

# Load CIFAR-10 dataset
def load_cifar10_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False)
    return train_loader, test_loader, test_set

# Train function
def train_model(model, train_loader, optimizer, loss_fn, device, epochs=5):
    model.train()
    train_acc = []

    for epoch in range(epochs):
        correct, total = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs.data, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        accuracy = 100 * correct / total
        train_acc.append(accuracy)
        print(f"Epoch {epoch+1}: Train Accuracy = {accuracy:.2f}%")

    return train_acc

# Evaluate accuracy on test set
def evaluate_model(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs.data, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total

# Plot training accuracy curve
def plot_accuracy(train_acc):
    plt.figure()
    plt.plot(range(1, len(train_acc)+1), train_acc, marker='o')
    plt.title("CIFAR-10 Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True)
    plt.savefig("cifar10_train_accuracy.png")
    plt.close()
    print("Saved plot as 'cifar10_train_accuracy.png'")

# Show a few predictions
def show_sample_predictions(model, test_set, device, class_names):
    import numpy as np
    from torchvision.utils import make_grid

    model.eval()
    figure = plt.figure(figsize=(10, 4))
    for i in range(6):
        image, label = test_set[i]
        image_batch = image.unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(image_batch)
            _, predicted = torch.max(output.data, 1)
        image_np = image.permute(1, 2, 0).numpy() * 0.5 + 0.5  # unnormalize
        plt.subplot(2, 3, i+1)
        plt.imshow(image_np)
        plt.title(f"Predicted: {class_names[predicted.item()]}")
        plt.axis('off')
    plt.tight_layout()
    plt.savefig("cifar10_sample_predictions.png")
    plt.close()
    print("Saved prediction samples to 'cifar10_sample_predictions.png'")

# main function
def main(argv):
    if len(argv) > 1:
        print("No command line arguments expected.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader, test_set = load_cifar10_data()
    model = CIFARClassifier().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.NLLLoss()

    print("Training CIFAR-10 model...")
    train_acc = train_model(model, train_loader, optimizer, loss_fn, device, epochs=5)

    test_acc = evaluate_model(model, test_loader, device)
    print(f"Test Accuracy on CIFAR-10: {test_acc:.2f}%")

    plot_accuracy(train_acc)

    # Show sample predictions
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
    show_sample_predictions(model, test_set, device, class_names)

if __name__ == "__main__":
    main(sys.argv)
