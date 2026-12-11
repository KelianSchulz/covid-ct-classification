import os
from preprocess import data_loader_func
import torch
import torch.nn as nn
from model import create_model
import mlflow

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", ".")
os.makedirs(OUTPUT_DIR, exist_ok=True)

checkpoint_path = os.path.join(OUTPUT_DIR, "best_model.pth")

LEARNING_RATE = 0.0001
NUM_EPOCHS = 15

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Using device:", device)

train_loader, val_loader, test_loader = data_loader_func()

model = create_model()
model.to(device)

loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),LEARNING_RATE )






def train(model, loader, val_loader, loss_function, optimizer, device, num_epochs):
        
    best_val_acc = 0.0

    for epochs in  range (num_epochs):
        model.train()
        total_loss = 0.0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)


            outputs = model(images)
            loss = loss_function(outputs,labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss = total_loss + loss.item()
                


        avg_loss = total_loss / len(loader)
        val_accuracy = evaluate(model, val_loader, device)
        print("Epoch", epochs + 1, "| avg loss:", avg_loss, "| val accuracy:", val_accuracy)
        mlflow.log_metric("train_loss", avg_loss, step=epochs)
        mlflow.log_metric("val_acc", val_accuracy, step=epochs)
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            torch.save(model.state_dict(), checkpoint_path)
            print("Best model saved")
            
    return best_val_acc



def evaluate(model, loader, device):

    model.eval()
    correct = 0
    total = 0
  
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            pred = torch.argmax(outputs, dim = 1)

            correct = correct + (pred == labels).sum().item()
            total = total + labels.size(0)

    acc = correct / total
    return acc        

if __name__ == "__main__":
    mlflow.set_experiment("covid-ct-classification")

    with mlflow.start_run(run_name=f"lr_{LEARNING_RATE}"):
        mlflow.log_param("learning_rate", LEARNING_RATE)
        mlflow.log_param("num_epochs", NUM_EPOCHS)

        best_accuracy = train(model, train_loader, val_loader, loss_function, optimizer, device, NUM_EPOCHS)
        print("Best validation accuracy:", best_accuracy)

        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        mlflow.pytorch.log_model(model, name="model", serialization_format="pickle", registered_model_name="covid-ct-classifier")
        model.to(device)
        

        test_accuracy = evaluate(model, test_loader, device)
        print("Test accuracy:", test_accuracy)

        mlflow.log_metric("best_val_accuracy", best_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)
