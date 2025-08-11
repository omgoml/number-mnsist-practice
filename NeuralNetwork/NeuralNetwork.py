import numpy as np
from numpy.typing import NDArray
import pickle
import json
from pathlib import Path
from NeuralNetwork.util import loss_calculation, accuracy_calucation, _one_hot_encode

class NeuralNetwork:
    def __init__(self,
        input_size: int,
        hidden_layers: list[int],
        output_size: int,
        learning_rate: float = 0.01,
        weight_init: str = "he"
        ) -> None:

        self.architectures: list[int] = [input_size] + hidden_layers + [output_size]
        self.output_size = output_size
        self.learning_rate = learning_rate 
        
        #defining weights and biases for later calculation
        self.weights: list[NDArray] = []
        self.biases: list[NDArray] = []
        self._initialize_parameter(weight_init)

    def _initialize_parameter(self, method: str) -> None:
        
        np.random.seed(42)

        for i in range(len(self.architectures) - 1):
            #number of neuros in the layer which give input data 
            fan_in = self.architectures[i] 
            #number of neuro in the recieved layer 
            fan_out = self.architectures[i + 1]
            
            if method == "he":
                limit = np.sqrt(2.0 / fan_in)
                weight = np.random.normal(0, limit, size = (fan_out, fan_in))
            elif method == "xavier":
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                weight = np.random.uniform(-limit, limit, size = (fan_out, fan_in))
            else:
                weight = np.random.randn(fan_out, fan_in) * 0.01

            self.weights.append(weight)

            biases = np.zeros(fan_out)

            self.biases.append(biases.reshape(-1,1))

    def _softmax(self,x:NDArray):

        if x.ndim == 1:
            x = x.reshape(-1,1) 

        exp = np.exp(x - np.max(x, axis=0, keepdims=True))
        return exp / np.sum(exp, axis=0, keepdims=True)

    def _relu(self,x):
        return np.maximum(0,x) 

    def _relu_derivative(self, x):
        return (x > 0).astype(float)

    def forward(self, input_data) -> NDArray:
        if input_data.ndim == 1:
            input_data = input_data.reshape(-1,1)

        self.activations: list[NDArray] = [input_data.T]
        self.z_values: list[NDArray] = []

        for i in range(len(self.weights) - 1):
            z_value = np.clip(np.dot(self.weights[i], self.activations[i]) + self.biases[i], -500,500)
            self.z_values.append(z_value) 
            activation_value = self._relu(z_value)
            self.activations.append(activation_value)

        z_output = np.clip(np.dot(self.weights[-1], self.activations[-1]) + self.biases[-1], -500,500)
        self.z_values.append(z_output)
        output_activation = self._softmax(z_output)
        self.activations.append(output_activation) 

        return self.activations[-1]

    def backward(self, y_true:NDArray, y_pred:NDArray) -> None:
        num_classes = self.output_size
        if y_true.ndim == 1 or (y_true.ndim == 2 and y_true.shape[1] == 1):
            one_hot_y = _one_hot_encode(y_true, num_classes).T
        else:
            one_hot_y = y_true.T
        batch_size = one_hot_y.shape[1]

        delta = y_pred - one_hot_y

        for i in reversed(range(len(self.weights))):
            dW = np.dot(delta, self.activations[i].T) / batch_size
            dB = np.mean(delta, axis=1, keepdims=True)

            self.weights[i] = self.weights[i] - self.learning_rate * dW
            self.biases[i] = self.biases[i] - self.learning_rate * dB

            if i > 0:
                delta = np.dot(self.weights[i].T, delta) * self._relu_derivative(self.z_values[i - 1])

    def train(self, training_data: NDArray, training_labels:NDArray, epochs: int = 1000,
              verbose: bool = True, batch_size: int | None = None, validation_data: tuple | None = None):
        
        if batch_size is None:
            batch_size = training_data.shape[0]
    
        history = {"loss": [], "accuracy": []}
        
        if validation_data is not None:
            history.update({"val_loss": [], "val_accruracy":[]})
       
        for epoch in range(epochs):
            indices = np.random.permutation(training_data.shape[0])
            data_shuffled = training_data[indices]
            labels_shuffled = training_labels[indices]
            
            epoch_loss = 0 
            epoch_accuracy = 0 
            num_batches = 0 

            for i in range(0, training_data.shape[0], batch_size):
                data_batch = data_shuffled[i:i + batch_size]
                labels_batch = labels_shuffled[i:i + batch_size]

                prediction = self.forward(data_batch)
                self.backward(y_true = labels_batch, y_pred = prediction)

                loss = loss_calculation(y_true = labels_batch, y_pred=prediction)
                accuracy = accuracy_calucation(y_true=labels_batch, y_pred=prediction)

                epoch_loss += loss 
                epoch_accuracy += accuracy
                num_batches += 1 

            avg_loss = epoch_loss / num_batches 
            avg_accuracy = epoch_accuracy / num_batches

            history["loss"].append(avg_loss)
            history["accuracy"].append(avg_accuracy)

            val_loss = 0.0 
            val_accuracy = 0.0
            best_accuracy = float("-inf") 


            if validation_data is not None:
                X_val, Y_val = validation_data
                prediction = self.forward(X_val)
                val_loss = loss_calculation(y_true=Y_val,y_pred=prediction)
                val_accuracy = accuracy_calucation(y_true=Y_val, y_pred=prediction)

                history["loss"].append(val_loss)
                history["accuracy"].append(val_accuracy)
                
            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {avg_accuracy:.4f}", end="")
                if validation_data is not None:
                    print(f" - Val Loss: {val_loss:.4f} - Val Accuracy: {val_accuracy:.4f}")
                else:
                    print()
                
        return history

    def predict(self, input_data:NDArray):
        return self.forward(input_data)

    def evaluate(self, input_data: NDArray, y_true:NDArray): 
        prediction = self.predict(input_data)

        loss = loss_calculation(y_true, prediction)
        accuracy = accuracy_calucation(y_true, prediction)

        return {"loss": loss, "accuracy": accuracy}

    def save(self,file_path:str, format:str = "pickle"):
        Path(file_path).parent.mkdir(parents=True,exist_ok=True)

        model_data = {
            "architectures" : self.architectures,
            "output_size" : self.output_size,
            "weights" : self.weights,
            "biases" : self.biases,
            "learning_rate" : self.learning_rate
        }

        if format.lower() == "pickle":
            with open(file_path, "wb") as file:
                pickle.dump(model_data, file)

        elif format.lower() == "numpy":
            metadata_file = file_path.replace('.npz', '_metadata.json')

            arrays_to_save = {}

            for i, (w,b) in enumerate(zip(self.weights, self.biases)):
                arrays_to_save[f'weight_{i}'] = w
                arrays_to_save[f'bias_{i}'] = b

            metadata = {
                'architectures': self.architectures,
                'output_size': self.output_size,
                'learning_rate': self.learning_rate,
            }
            
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

        else:
            raise ValueError("Format must be either 'pickle' or 'numpy'")

    @classmethod
    def load(cls, file_path: str, format: str = "pickle") -> 'NeuralNetwork':
        if format.lower() == "pickle":
            with open(file_path, "rb") as file:
                model = pickle.load(file)
                    
            architectures = model["architectures"]
            input_size = architectures[0]
            hidden_layers = architectures[1:-1]
            output_size = architectures[-1]
            learning_rate = model["learning_rate"]

            network = cls(input_size,hidden_layers,output_size,learning_rate)

            network.weights = model["weights"]
            network.biases = model["biases"]

            return network
        
        elif format.lower() == "numpy":
            data = np.load(file_path)

            metadata_file = file_path.replace(".npz", "_metadata.json")

            with open(metadata_file, "r") as file:
                metadata = json.load(file)

            architectures = metadata['architectures']
            input_size = architectures[0]
            hidden_layers = architectures[1:-1]
            output_size = architectures[-1]
            learning_rate = metadata['learning_rate']
            
            network = cls(input_size, hidden_layers, output_size, learning_rate)
            
            network.weights = []
            network.biases = []

            for i in range(len(architectures)):
                network.weights.append(data[f'weight_{i}'])
                network.biases.append(data[f'bias_{i}'])  

            return network

        else:
            raise ValueError("Format must be either 'pickle' or 'numpy'")
