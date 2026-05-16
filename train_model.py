import os
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from PIL import Image
import pickle

IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 10
MODEL_PATH = 'fruit_freshness_model.h5'
LABEL_PATH = 'idx_to_label.pkl'

def load_dataset():
    images = []
    labels = []
    label_map = {}
    label_idx = 0
    
    base_path = Path('.')
    
    for fruit_dir in sorted(base_path.iterdir()):
        if not fruit_dir.is_dir() or fruit_dir.name in ['__pycache__', '.git']:
            continue
        
        for status_dir in ['Fresh', 'Rotten']:
            status_path = fruit_dir / status_dir
            if not status_path.exists():
                continue
            
            if status_dir not in label_map:
                label_map[status_dir] = label_idx
                label_idx += 1
            
            label_value = label_map[status_dir]
            count = 0
            
            for filename in os.listdir(status_path):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.jfif')):
                    try:
                        img_path = status_path / filename
                        img = Image.open(img_path).convert('RGB')
                        img = img.resize((IMG_SIZE, IMG_SIZE))
                        img_array = np.array(img, dtype=np.float32) / 255.0
                        images.append(img_array)
                        labels.append(label_value)
                        count += 1
                    except:
                        pass
            
            print(f"Loaded {count} {fruit_dir.name} {status_dir} images")
    
    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    
    idx_to_label = {v: k for k, v in label_map.items()}
    with open(LABEL_PATH, 'wb') as f:
        pickle.dump(idx_to_label, f)
    
    return X, y, label_map

def build_model():
    model = keras.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(2, activation='softmax')
    ])
    return model

def train():
    print("Loading dataset...")
    X, y, label_map = load_dataset()
    
    print(f"Total images: {len(X)}")
    print(f"Labels: {label_map}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training: {len(X_train)}, Testing: {len(X_test)}")
    
    model = build_model()
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Training...")
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)
    
    loss, acc = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {acc:.2%}")
    
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == '__main__':
    train()
