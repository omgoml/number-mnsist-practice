from matplotlib.pyplot import axis
import numpy as np
from numpy.typing import NDArray 

def _one_hot_encode(labels, num_classes):
    """A helper function to safely one-hot encode labels."""
    y_true_flat = labels.flatten()
    one_hot_y = np.zeros((y_true_flat.size, num_classes))
    one_hot_y[np.arange(y_true_flat.size), y_true_flat] = 1
    return one_hot_y

def loss_calculation(y_true: NDArray, y_pred:NDArray):
    
    batch_size = y_pred.shape[1] if y_pred.ndim > 1 else 1
    num_classes = y_pred.shape[0] if y_pred.ndim > 1 else len(y_pred)

    if y_true.ndim == 1: 
        y_true_flat = y_true 
    else:
        y_true_flat = y_true.flatten()

    y_true_onehot = _one_hot_encode(y_true_flat, num_classes)

    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1,1)

    y_pred_transpossed = y_pred.T
    y_pred_clipped = np.clip(y_pred_transpossed, 1e-15, 1 - 1e-15)

    loss = -np.mean(np.sum(y_true_onehot * np.log(y_pred_clipped), axis=1))
    return float(loss)
    
def accuracy_calucation(y_true:NDArray, y_pred:NDArray):
    
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1,1)

    predictions = np.argmax(y_pred, axis=0)

    if y_true.ndim == 2:
        y_true = y_true.flatten()
        
    y_true = y_true[:len(predictions)]

    return float(np.mean(predictions == y_true))
