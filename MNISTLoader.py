import numpy as np 
import matplotlib.pyplot as plt 
import os

def mnist_loader(image_path, label_path):
    with open(image_path, "rb") as image_file:
        magic = int.from_bytes(image_file.read(4), "big")
        num_images = int.from_bytes(image_file.read(4), 'big')
        rows = int.from_bytes(image_file.read(4), 'big')
        cols = int.from_bytes(image_file.read(4), 'big')
        images = np.frombuffer(image_file.read(), dtype=np.uint8)
        images = images.reshape(num_images, rows, cols)
    
    with open(label_path,"rb") as label_file:
        magic = int.from_bytes(label_file.read(4), "big")
        num_labels = int.from_bytes(label_file.read(4),"big")

        labels = np.frombuffer(label_file.read(), dtype=np.uint8)


    return images, labels

train_images_file =os.path.join("mnist_data", 'train-images.idx3-ubyte')
train_labels_file = os.path.join("mnist_data",'train-labels.idx1-ubyte')
test_images_file = os.path.join("mnist_data","t10k-images.idx3-ubyte")
test_labels_file = os.path.join("mnist_data", "t10k-labels.idx1-ubyte")

def display_image(index, images_to_display, labels_to_display):
    """
    Displays an image from the dataset along with its label.
    
    Args:
        index (int): The index of the image to display.
        images_to_display (numpy.ndarray): The array of images.
        labels_to_display (numpy.ndarray): The array of labels.
    """
    if index >= len(images_to_display):
        print(f"Error: Index {index} is out of bounds. The dataset has {len(images_to_display)} images.")
        return

    current_image = images_to_display[index]
    current_label = labels_to_display[index]

    plt.imshow(current_image, cmap='gray')
    plt.title(f"Label: {current_label}")
    plt.axis('off')
    plt.show()

# Let's visualize a few examples from the training set to see if our loader works correctly.
