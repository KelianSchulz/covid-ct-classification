from torchvision import transforms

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
