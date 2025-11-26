import cv2
import joblib
from skimage.feature import hog
from sklearn.svm import SVC
import os
import numpy as np

def extract_hog(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128, 128))
    features, _ = hog(img, orientations=9, pixels_per_cell=(8, 8),
                      cells_per_block=(2, 2), visualize=True)
    return features

# Train SVM
def train_svm_model(notes_folder, not_notes_folder):
    X, y = [], []

    # Notes = 1
    for img in os.listdir(notes_folder):
        features = extract_hog(os.path.join(notes_folder, img))
        X.append(features)
        y.append(1)

    # Not Notes = 0
    for img in os.listdir(not_notes_folder):
        features = extract_hog(os.path.join(not_notes_folder, img))
        X.append(features)
        y.append(0)

    svm = SVC(kernel='rbf', probability=True)
    svm.fit(X, y)

    joblib.dump(svm, "svm_model.pkl")
    print("SVM model saved.")

def predict_svm(image_path):
    svm = joblib.load("svm_model.pkl")
    features = extract_hog(image_path)
    pred = svm.predict([features])[0]
    prob = svm.predict_proba([features])[0]
    return pred, max(prob)