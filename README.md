# ECG CVD Detection

**Artificial Neural Network-Based CVD Detection and Classification Using ECG Signal Image Analysis**

A Streamlit web application that detects heart conditions from ECG images using a feature-based Artificial Neural Network (ANN). Users register and log in, upload an ECG image, and receive a predicted class with a confidence score, a short reason and a suggestion.

> **Disclaimer:** This project is for educational purposes only. It is not a medical diagnosis. Always consult a qualified doctor.

**Live app:** https://ecg-cvd-detection-bxue4rxztkbyw9liifvjb8.streamlit.app/

---

## Classes

| Label | Class |
|-------|-------|
| 0 | Normal |
| 1 | Myocardial Infarction |
| 2 | History of MI |
| 3 | Abnormal Heartbeat |

## How It Works

1. The user registers and logs in (accounts are stored in a MySQL-compatible database, passwords are stored as hashes).
2. The user uploads an ECG image (`.jpg`, `.jpeg` or `.png`).
3. Preprocessing: convert to grayscale, resize to 128 x 128, normalize to 0-1.
4. Feature extraction (54 features): mean, standard deviation, skewness, kurtosis and the first 50 FFT magnitudes.
5. The features are scaled and passed to the ANN, which predicts the class.
6. The app shows the result, confidence, reason and suggestion.

**Model:** Dense(128) > Dropout(0.5) > Dense(64) > Dropout(0.5) > Dense(32) > Dense(4, softmax)
**Test accuracy:** about 88% on the held-out test set (928 images).

## Project Structure

```
CVD Detection/
|-- app.py               Streamlit app (login, register, upload, results)
|-- predict.py           Loads the model and predicts from an image
|-- features.py          Feature extraction shared by training and prediction
|-- train_model.py       Trains the ANN and saves the model
|-- schema.sql           Database and table creation script
|-- requirements.txt     Python dependencies
|-- README.md
|-- model/
|   |-- ann_model.keras  Trained model
|   |-- scaler.joblib    Fitted feature scaler
|-- datasets/            ECG image dataset (needed only for training)
    |-- normal/
    |-- mi/
    |-- hmi/
    |-- abnormal/
```

## Run Locally

1. Install Python and MySQL, then create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Create the database: open MySQL (Workbench or command line) and run `schema.sql`.
4. Open `app.py`, find `get_db()`, and set your local MySQL password in the `password` default value.
   Do not create a `.streamlit/secrets.toml` file for local use (it is only for the online database).
5. (Optional) Train the model again. Put the images in `datasets/` (folders `normal`, `mi`, `hmi`, `abnormal`), then run:
   ```
   python train_model.py
   ```
   This saves `model/ann_model.keras`, `model/scaler.joblib` and the result charts.
6. Start the app:
   ```
   streamlit run app.py
   ```
   Open http://localhost:8501

## Deploy Online (Streamlit Community Cloud + TiDB Cloud)

1. Create a free MySQL-compatible database on **TiDB Cloud** and run `schema.sql` in its SQL Editor.
2. Upload these to a GitHub repository: `app.py`, `predict.py`, `features.py`, `requirements.txt` and the `model` folder (with `ann_model.keras` and `scaler.joblib`).
   Do not upload `datasets`, `venv` or any file containing passwords.
3. On **share.streamlit.io**, create a new app from the repository with `app.py` as the main file.
4. In **Advanced settings > Secrets**, add your database details:
   ```toml
   [mysql]
   host = "your-database-host"
   port = 4000
   user = "your-database-user"
   password = "your-database-password"
   database = "ecg_users"
   ```
5. Click **Deploy**. Never commit your secrets to GitHub.

## Technologies

Python, Streamlit, TensorFlow/Keras, scikit-learn, OpenCV, NumPy, SciPy, PyMySQL, TiDB Cloud / MySQL.

## Limitations

- The model uses summary features of the whole image, not the individual waveform, so it can misclassify some images (about 1 in 8 on the test set).
- Images that look different from the training data (different scan type, color or resolution) may give less reliable results.
- The dataset has several lead images per patient, so the real-world accuracy may be lower than the reported test accuracy.
