# PyTorch Neural Network and CNN Projects

This repository brings together two hands-on deep learning projects
implemented with **PyTorch**: a fully connected neural network for Iris
flower classification and a convolutional neural network (CNN) for
handwritten digit recognition using MNIST.

## Projects

### 1. Iris Flower Classification --- Fully Connected Neural Network

-   **Dataset:** Iris dataset (150 samples, 4 numerical features, 3
    flower classes).
-   **Model:** A feed-forward neural network built by subclassing
    `torch.nn.Module`.
-   **Architecture:** 4 input features → 8-neuron hidden layer →
    9-neuron hidden layer → 3 output classes.
-   **Training:** ReLU activations, Cross-Entropy loss, Adam optimizer
    (learning rate 0.01), and 100 training epochs.
-   **Evaluation:** Uses a train/test split (80/20), evaluates
    predictions on held-out test data, plots training loss, and tests
    predictions on individual Iris samples.
-   **Model persistence:** Saves and reloads trained model weights using
    `state_dict()`.

### 2. Handwritten Digit Recognition --- Convolutional Neural Network

-   **Dataset:** MNIST handwritten digit dataset (60,000 training images
    and 10,000 test images).
-   **Preprocessing:** Converts image data to PyTorch tensors and loads
    it in batches using `DataLoader`.
-   **Model:** A CNN with two convolutional layers (1→6 and 6→16
    channels), ReLU activations, and 2×2 max-pooling layers.
-   **Classifier:** Flattened convolutional features are passed through
    fully connected layers (400→120→84→10) to classify digits 0--9.
-   **Training:** Uses Cross-Entropy loss, Adam optimizer (learning rate
    0.001), and 5 epochs.
-   **Evaluation:** Tracks training and test correctness, plots loss and
    accuracy across epochs, calculates test-set accuracy, and runs
    inference on an individual test image.

## Tech Stack

-   Python
-   PyTorch (`torch`, `torch.nn`, `torchvision`)
-   NumPy
-   Pandas
-   Matplotlib
-   scikit-learn

## Repository Structure

``` text
.
├── Simple_NeuralNetwork.ipynb   # Iris classification using a feed-forward neural network
├── CNN.ipynb                   # MNIST digit classification using a CNN
└── README.md
```

## Getting Started

1.  Clone the repository:

    ``` bash
    git clone <your-repository-url>
    cd <your-repository-folder>
    ```

2.  Install the required packages:

    ``` bash
    pip install torch torchvision numpy pandas matplotlib scikit-learn jupyter
    ```

3.  Start Jupyter:

    ``` bash
    jupyter notebook
    ```

4.  Open either notebook and run the cells in order. The notebooks
    download/load their datasets as part of the workflow.

## Learning Outcomes

-   Building neural network architectures with `torch.nn.Module`.
-   Understanding forward propagation, loss functions, backpropagation,
    and optimizer updates.
-   Working with tabular and image datasets.
-   Implementing convolution, max pooling, flattening, and fully
    connected classification layers.
-   Evaluating model predictions and visualizing training behaviour.

------------------------------------------------------------------------

**Note:** These are two separate classification experiments collected in
one repository: the Iris feed-forward network and the MNIST CNN. Report
measured accuracy values only after running the notebooks in your
environment.
