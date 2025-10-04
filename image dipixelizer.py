# Step 1: Import Libraries
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, transform

# Step 2: Load Dataset (DIV2K or any HR images)
# For demo, we use an example image
image = io.imread("sample_image.jpg")
image = transform.resize(image, (128, 128))  # make uniform size
low_res = transform.resize(image, (32, 32))  # create low-res version
low_res = transform.resize(low_res, (128, 128))  # upscale back for model input

# Step 3: Build EDSR Model (simplified)
def edsr(scale=2, num_res_blocks=8):
    inputs = layers.Input(shape=(128, 128, 3))
    x = layers.Conv2D(64, 3, padding="same")(inputs)
    res = x
    for _ in range(num_res_blocks):
        res = layers.Conv2D(64, 3, padding="same", activation="relu")(res)
        res = layers.Conv2D(64, 3, padding="same")(res)
        x = layers.Add()([x, res])
    outputs = layers.Conv2D(3, 3, padding="same")(x)
    return models.Model(inputs, outputs)

model = edsr()
model.compile(optimizer="adam", loss="mse")

# Step 4: Train (demo with 1 image)
x_train = np.expand_dims(low_res, axis=0)
y_train = np.expand_dims(image, axis=0)

model.fit(x_train, y_train, epochs=5)

# Step 5: Test
pred = model.predict(x_train)
plt.subplot(1,3,1); plt.title("Low-Res"); plt.imshow(low_res)
plt.subplot(1,3,2); plt.title("Original"); plt.imshow(image)
plt.subplot(1,3,3); plt.title("Enhanced"); plt.imshow(pred[0])
plt.show()
