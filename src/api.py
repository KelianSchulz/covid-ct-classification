import io
import torch
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import mlflow
from torchvision import transforms

MODEL_URI = "models:/covid-ct-classifier/1"
CLASS_NAMES = ["non-COVID", "COVID"]


model = mlflow.pytorch.load_model(MODEL_URI, map_location="cpu")
model.eval()
print("Model loaded:", MODEL_URI)

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def prepare_image(image):
    image = image.convert("RGB")
    image_tensor = image_transform(image)
    image_tensor = image_tensor.unsqueeze(0)
    return image_tensor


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
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    predicted_index = torch.argmax(probabilities, dim=1).item()
    probability = probabilities[0][predicted_index].item()

    return {
        "prediction": CLASS_NAMES[predicted_index],
        "probability": round(probability, 4),
    }