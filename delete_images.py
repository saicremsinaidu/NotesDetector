# from keras.preprocessing.image import img_to_array  # type: ignore
# from keras.models import load_model  # type: ignore
# import numpy as np
# import argparse
# import imutils
# import cv2
# import os
# import shutil

# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# backup_dir = 'backup_images'
# if not os.path.exists(backup_dir):
#     os.makedirs(backup_dir)

# examples = 'test_images'
# image_files = [f for f in os.listdir(examples) if os.path.isfile(os.path.join(examples, f))]
# total_images = len(image_files)

# model = load_model('mymodel.keras')

# for index, img in enumerate(image_files, start=1):
#     img_path = os.path.join(examples, img)
#     image = cv2.imread(img_path)
#     if image is None:
#         print(f"Warning: Unable to load image {img}. Skipping...")
#         continue

#     image = cv2.resize(image, (28, 28))
#     image = image.astype('float') / 255.0
#     image = img_to_array(image)
#     image = np.expand_dims(image, axis=0)

#     (not_notes, notes) = model.predict(image, verbose=0)[0]
#     label = 'notes' if notes > not_notes else "not_notes"
#     proba = notes if notes > not_notes else not_notes
#     label_text = "{}: {:.2f}%".format(label, proba * 100)

#     if notes > not_notes:
#         backup_path = os.path.join(backup_dir, img)
#         shutil.move(img_path, backup_path)
#         print(f"Moved {img} to {backup_dir}")

#     progress = (index / total_images) * 100
#     print(f"{img_path} - {label_text} - {progress:.0f}% completed ({index}/{total_images})")


from keras.preprocessing.image import img_to_array
from keras.models import load_model
import numpy as np
import cv2
import os
import shutil
import joblib
from svm_model import extract_hog   # NEW → HOG extractor for SVM

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Load models
cnn_model = load_model('mymodel.keras')
svm_model = joblib.load("svm_model.pkl")   # NEW → Load SVM model

# Directories
examples = 'test_images'
backup_dir = 'backup_images'

# Create backup folder if not exists
if not os.path.exists(backup_dir):
    os.makedirs(backup_dir)

# Get all images
image_files = [f for f in os.listdir(examples) if os.path.isfile(os.path.join(examples, f))]
total_images = len(image_files)

for index, img in enumerate(image_files, start=1):

    img_path = os.path.join(examples, img)
    image = cv2.imread(img_path)

    if image is None:
        print(f"Warning: Unable to load image {img}. Skipping...")
        continue

    # ---------------- CNN PREDICTION ----------------
    img_cnn = cv2.resize(image, (28, 28))
    img_cnn = img_cnn.astype("float") / 255.0
    img_cnn = img_to_array(img_cnn)
    img_cnn = np.expand_dims(img_cnn, axis=0)

    (not_notes, notes) = cnn_model.predict(img_cnn, verbose=0)[0]
    cnn_label = "notes" if notes > not_notes else "not_notes"
    cnn_conf = max(notes, not_notes)

    # ---------------- SVM PREDICTION ----------------
    hog_features = extract_hog(img_path)
    svm_pred = svm_model.predict([hog_features])[0]
    svm_label = "notes" if svm_pred == 1 else "not_notes"
    svm_conf = max(svm_model.predict_proba([hog_features])[0])

    # ---------------- FINAL DECISION = CNN ----------------
    final_label = cnn_label
    final_conf = cnn_conf

    # ---------------- MOVE FILE IF NOTES ----------------
    if final_label == "notes":
        shutil.move(img_path, os.path.join(backup_dir, img))
        action = f"Moved {img} → backup folder"
    else:
        action = "Kept in original folder"

    # ---------------- PRINT OUTPUT ----------------
    progress = (index / total_images) * 100

    print("\n--------------------------------------------")
    print(f"Image: {img}")
    print(f"SVM Prediction: {svm_label} ({svm_conf*100:.2f}%)")
    print(f"CNN Prediction: {cnn_label} ({cnn_conf*100:.2f}%)")
    print(f"FINAL: {final_label.upper()} ({final_conf*100:.2f}%)")
    print(f"Action: {action}")
    print(f"Progress: {progress:.0f}% ({index}/{total_images})")
    print("--------------------------------------------\n")