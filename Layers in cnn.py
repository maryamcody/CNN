import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers , models

#Image size and batch size
IMG_SIZE = (100,100)
BATCH_SIZE = 16

#load training images
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
)

#Load validation images
val_datagen = ImageDataGenerator(rescale=1./255)

train_datagen = train_datagen.flow_from_directorty(
    "fruit/train",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_datagen= val_datagen.flow_from_directory(
    "fruit/validation",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

#building CNN model
model = models.Sequential([

#convolutional layer 1
layers.conv2D(32, (3,3), activation="relu", input_shape=(100,100,3)),

#pooling layer 1
layers.MaxPooling2D((2,2))

#convolutional layer 2
layers.Conv2D(64, (3,3), activation="relu"),

#pooling layer 2
layers.MaxPooling2D((2,2))

#convert features maps into vector
layers.Flatten(),

#Hidden layer
layers.Dense(128, activation="relu"),

#output layer
layers.Dense(3, activation="softmax")
])

#compile the model
model.compile(optimizer="adam",loss="categorical_crossentropy", metrics=["accuracy"])

#train the model
history= model.fit(train_generator, validation_data=val_generator, epochs=10)

#save model
model.save("fruit_classifier.h5")
print("Model saved successfully!")

import numpy as np
from tensorflow.keras.preprocessing import image

model= tf.keras.models.load_moddel("fruit_classifier.h5")
img=image.load_img(
    "test_fruit.jpg", target_size=(100,100)
)
img_array=image.img_to_array(img)
img_array=img_array/255.0
img_array=np.expand_dims(img_array, axis=0)

prediction= model.predict(img_array)

classes= ["apple", "banana", "orange"]

print("Predicted class:", classes[np.argmax(prediction)])



