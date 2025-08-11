from NeuralNetwork.NeuralNetwork import NeuralNetwork
from MNISTLoader import mnist_loader, train_images_file, train_labels_file, test_images_file, test_labels_file
import os
import numpy as np
from ImageLoader import load_image

def main() -> None:
    train_images, train_labels = mnist_loader(train_images_file, train_labels_file)
    test_images, test_labels = mnist_loader(test_images_file, test_labels_file)

    if train_images_file is not None and test_images is not None:
        X_train = train_images.reshape(train_images.shape[0], -1) / 255.0
        Y_train = train_labels

        X_test = test_images.reshape(test_images.shape[0], -1) / 255.0
        Y_test = test_labels

        model_path = "models/mnist_model.pkl"
        train_new_model = False

        if train_new_model or not os.path.exists(model_path):
            print("Training new model...")
            
            # Create and train new network
            nn = NeuralNetwork(
                input_size=784,
                hidden_layers=[128,64],
                output_size=10,
                learning_rate=0.01,
                weight_init="he"
            )

            # Train the network
            history = nn.train(
                training_data=X_train, 
                training_labels=Y_train, 
                epochs=1000, 
                batch_size=64, 
                validation_data=(X_test, Y_test)
            )

            # Save the trained model
            nn.save(model_path)
            print(f"Model saved to {model_path}")
            
            # Optional: Save training history
            import pickle
            with open("models/training_history.pkl", "wb") as f:
                pickle.dump(history, f)
            print("Training history saved")
            
        else:
            print(f"Loading existing model from {model_path}")
            nn = NeuralNetwork.load(model_path)

        # Evaluate the model (whether newly trained or loaded)
        print("\nEvaluating model...")
        evaluation_results = nn.evaluate(input_data=X_test, y_true=Y_test)

        print(f"Final Test Loss: {evaluation_results['loss']:.4f}")
        print(f"Final Test Accuracy: {evaluation_results['accuracy']:.4f}")

        #img = load_image("test_sample.png")
        #prediction = nn.predict(img)
        #print(np.argmax(prediction))     

if __name__ == "__main__":
    main()
