from PIL import Image
import numpy as np
from numpy.typing import NDArray 
import matplotlib.pyplot as plt

def load_image(image_path:str, target_size: tuple[int,int] = (28,28), normalize = True) -> NDArray:
    img = Image.open(image_path).convert("L").resize(target_size)
    img_array = np.array(img)   
    if normalize:
        img_array = img_array / 255.0
    
    plt.imshow(img_array.reshape(28,28), cmap="gray")
    plt.show()

    return 1.0 - img_array.flatten().reshape(1,-1)

