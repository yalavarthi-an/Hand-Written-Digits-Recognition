'''
    Anish Yalavarthi  
    Pattern Recognition and Computer Vision  
    CS 5330  
'''

# import statements
import sys
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import cv2

# class definitions
class MyNetwork(nn.Module):
    def __init__(self):
        super(MyNetwork, self).__init__()
        self.first_conv_layer = nn.Conv2d(1, 10, kernel_size=5)
        self.max_pool_layer = nn.MaxPool2d(2, 2)
        self.second_conv_layer = nn.Conv2d(10, 20, kernel_size=5)
        self.dropout_layer = nn.Dropout(0.25)
        self.first_dense_layer = nn.Linear(20 * 4 * 4, 50)
        self.output_dense_layer = nn.Linear(50, 10)

    def forward(self, input_images):
        x = self.max_pool_layer(torch.relu(self.first_conv_layer(input_images)))
        x = self.dropout_layer(self.max_pool_layer(torch.relu(self.second_conv_layer(x))))
        x = x.view(-1, 20 * 4 * 4)
        x = torch.relu(self.first_dense_layer(x))
        x = self.output_dense_layer(x)
        return torch.log_softmax(x, dim=1)

# Loads test data and returns first image and label
def load_first_test_image():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    first_image, first_label = next(iter(test_loader))
    return first_image, first_label

# Visualize conv1 filters
def visualize_first_conv_filters(model):
    filters = model.first_conv_layer.weight.data.cpu().numpy()
    plt.figure(figsize=(10, 5))
    for i in range(10):
        plt.subplot(2, 5, i+1)
        plt.imshow(filters[i][0], cmap='gray')
        plt.title(f'Filter {i}')
        plt.axis('off')
    plt.suptitle("First Conv Layer Filters")
    plt.tight_layout()
    plt.savefig("conv1_filters.png")
    plt.close()
    print("Saved conv1_filters.png")

# Apply filters to first test image
def apply_filters_to_first_image(model, image_tensor):
    image_np = image_tensor[0][0].numpy()
    filters = model.first_conv_layer.weight.data.cpu().numpy()
    filtered_images = []

    for i in range(10):
        kernel = filters[i][0]
        filtered = cv2.filter2D(image_np, -1, kernel)
        filtered_images.append(filtered)

    plt.figure(figsize=(12, 6))
    for i in range(10):
        plt.subplot(2, 5, i+1)
        plt.imshow(filtered_images[i], cmap='gray')
        plt.title(f'Output {i}')
        plt.axis('off')
    plt.suptitle("Filter Outputs on First Test Image")
    plt.tight_layout()
    plt.savefig("conv1_filterResults.png")
    plt.close()
    print("Saved conv1_filterResults.png")

# main function
def main(command_line_args):
    if len(command_line_args) > 1:
        print("No command line arguments expected.")
        return

    # Load model
    model = MyNetwork()
    model.load_state_dict(torch.load("mnist_model.pth", map_location=torch.device('cpu')))
    model.eval()

    # Print network structure
    print("Loaded Network Architecture:")
    print(model)

    # Visualize filters
    visualize_first_conv_filters(model)

    # Apply filters to first test image
    test_image, test_label = load_first_test_image()
    apply_filters_to_first_image(model, test_image)

if __name__ == "__main__":
    main(sys.argv)
