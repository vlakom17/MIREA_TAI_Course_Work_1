from PIL import Image, ImageOps
from torchvision import transforms

def pad_to_square(img):
    w, h = img.size
    size = max(w, h)

    left = (size - w) // 2
    top = (size - h) // 2

    return ImageOps.expand(
        img,
        border=(left, top, size - w - left, size - h - top),
        fill=0
    )

convnext_transform = transforms.Compose([
    transforms.Lambda(pad_to_square),
    transforms.Resize(
        (224, 224),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

msk_transform = transforms.Compose([
    transforms.Lambda(
        lambda img: img.transpose(Image.Transpose.TRANSPOSE)
    ),
    transforms.Lambda(pad_to_square),
    transforms.Resize(
        (224, 224),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.24893857230392155] * 3,
        std=[0.27386151960784316] * 3
    )
])

def prepare_image(image: Image.Image, model_name="convnext"):
    image = image.convert("L")

    if model_name == "convnext":
        return convnext_transform(image).unsqueeze(0)

    if model_name == "msk":
        return msk_transform(image).unsqueeze(0)

    raise ValueError(f"Неизвестная модель: {model_name}")