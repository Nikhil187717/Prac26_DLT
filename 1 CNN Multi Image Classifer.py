import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
import matplotlib.pyplot as plt

# ----------------------------------
# Step 1: Load Dataset
# ----------------------------------
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# Normalize pixel values
X_train, X_test = X_train / 255.0, X_test / 255.0

# ----------------------------------
# Step 2: Build CNN Model
# ----------------------------------
model = models.Sequential()

# Single Convolution Layer
model.add(layers.Conv2D(
    filters=32,
    kernel_size=(3, 3),
    activation='relu',
    input_shape=(32, 32, 3)
))

model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Flatten())

model.add(layers.Dense(64, activation='relu'))

# Output layer for multi-class classification
model.add(layers.Dense(10, activation='softmax'))

# ----------------------------------
# Step 3: Compile Model
# ----------------------------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ----------------------------------
# Step 4: Train Model
# ----------------------------------
history = model.fit(
    X_train, y_train,
    epochs=5,
    validation_data=(X_test, y_test)
)

# ----------------------------------
# Step 5: Evaluate Model
# ----------------------------------
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print("\nTest Accuracy:", test_accuracy)

# ----------------------------------
# Step 6: Plot Accuracy
# ----------------------------------
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title("CNN Accuracy")
plt.show()
