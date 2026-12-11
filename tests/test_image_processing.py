from PIL import Image
from image_processing import prepare_image


def test_prepare_image_returns_correct_shape():
    fake_image = Image.new("L", (512, 512))
    image_tensor = prepare_image(fake_image)
    assert image_tensor.shape == (1, 3, 224, 224)
