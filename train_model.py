import numpy as np
from tensorflow.keras import layers, models, utils

# Load prepared data
X = np.load("X.npy")  # shape (num_samples, 32, 40)
Y = np.load("Y.npy")

n_classes = len(set(Y))
X = X[..., np.newaxis]  # add channel dimension
Y = utils.to_categorical(Y, n_classes)

# Build CNN
model = models.Sequential([
    layers.Input(shape=X.shape[1:]),
    layers.Conv2D(16, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(n_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Train
model.fit(X, Y, epochs=15, batch_size=32, validation_split=0.15)

# Save model
model.save("keyword_model.h5")
print("Model trained and saved!")
