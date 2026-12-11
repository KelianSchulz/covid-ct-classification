import io
import os
import torch
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import mlflow
from image_processing import prepare_image

MODEL_URI = os.environ.get("MODEL_URI", "models:/covid-ct-classifier/1")
CLASS_NAMES = ["non-COVID", "COVID"]


model = None

def get_model():
    global model
    if model is None:
        model = mlflow.pytorch.load_model(MODEL_URI, map_location="cpu")
        model.eval()
        print("Model loaded:", MODEL_URI)
    return model

app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    image_bytes = file.file.read()
    image = Image.open(io.BytesIO(image_bytes))
    image_tensor = prepare_image(image)

    with torch.no_grad():
        outputs = get_model()(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    predicted_index = torch.argmax(probabilities, dim=1).item()
    probability = probabilities[0][predicted_index].item()

    return {
        "prediction": CLASS_NAMES[predicted_index],
        "probability": round(probability, 4)
    }