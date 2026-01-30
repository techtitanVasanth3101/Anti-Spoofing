import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Lambda
import numpy as np

def create_siamese_model(input_shape):
    # Define the input
    input = Input(input_shape)

    # Create the convolutional layers
    x = Conv2D(64, (10, 10), activation='relu')(input)
    x = MaxPooling2D()(x)
    x = Conv2D(128, (7, 7), activation='relu')(x)
    x = MaxPooling2D()(x)
    x = Conv2D(128, (4, 4), activation='relu')(x)
    x = MaxPooling2D()(x)
    x = Conv2D(256, (4, 4), activation='relu')(x)
    x = Flatten()(x)
    x = Dense(4096, activation='sigmoid')(x)

    # Define the subnetwork
    subnetwork = Model(input, x)

    # Create the inputs for the Siamese network
    input_a = Input(input_shape)
    input_b = Input(input_shape)

    # Generate the feature vectors for the two inputs
    processed_a = subnetwork(input_a)
    processed_b = subnetwork(input_b)

    # Compute the Euclidean distance between the feature vectors
    def euclidean_distance(vectors):
        (featsA, featsB) = vectors
        sum_squared = tf.reduce_sum(tf.square(featsA - featsB), axis=1, keepdims=True)
        return tf.sqrt(sum_squared)

    distance = Lambda(euclidean_distance)([processed_a, processed_b])

    # Define the output layer
    output = Dense(1, activation='sigmoid')(distance)

    # Create the Siamese model
    siamese_model = Model([input_a, input_b], output)

    # Compile the model
    siamese_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

    return siamese_model

# Define the input shape
input_shape = (224, 224, 3)

# Create the Siamese model
siamese_model = create_siamese_model(input_shape)

# Print the model summary
siamese_model.summary()
