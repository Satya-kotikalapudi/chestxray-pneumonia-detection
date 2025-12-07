from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
import os

def train_model():
    # ✅ Check if model already exists
    if os.path.exists('pneumonia_model.h5'):
        print("🔁 Loading saved model...")
        return load_model('pneumonia_model.h5')

    print("🧠 Training new model...")
    train_datagen = ImageDataGenerator(rescale=1./255)
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_set = train_datagen.flow_from_directory(
        '../chest_xray/train',
        target_size=(64, 64),
        batch_size=32,
        class_mode='binary'
    )

    val_set = val_datagen.flow_from_directory(
        '../chest_xray/val',
        target_size=(64, 64),
        batch_size=32,
        class_mode='binary'
    )

    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 3)),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(train_set, validation_data=val_set, epochs=10)

    # ✅ Save model after training
    model.save('pneumonia_model.h5')
    print("✅ Model saved as pneumonia_model.h5")

    return model