import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from model import THRESHOLDS, predict
from preprocessing import pad_to_square

def make_gradcam(model, tensor, image, model_name="convnext", target_class=None):
    if model_name == "ensemble":
        convnext_model, msk_model = model
        convnext_tensor, msk_tensor = tensor

        if target_class is None:
            result = predict(model, tensor, "ensemble")
            target_class = int(result["class"] == "Эрозия")

        return {
            "convnext": make_gradcam(
                convnext_model,
                convnext_tensor,
                image,
                "convnext",
                target_class
            ),
            "msk": make_gradcam(
                msk_model,
                msk_tensor,
                image,
                "msk",
                target_class
            )
        }

    # Выбор последнего сверточного блока
    if model_name == "convnext":
        target_layer = model.stages[-1]

    elif model_name == "msk":
        target_layer = model.encoder.stages[-1]

    else:
        raise ValueError(f"Неизвестная модель: {model_name}")

    activations = []

    def save_activations(module, inputs, output):
        activations.append(output)

    handle = target_layer.register_forward_hook(
        save_activations
    )

    try:
        with torch.inference_mode(False), torch.enable_grad():
            x = tensor.detach().clone().requires_grad_(True)

            logit = model(x).reshape(-1)[0]
            probability = logit.detach().sigmoid().item()

            if target_class is None:
                target_class = int(
                    probability >= THRESHOLDS[model_name]
                )

            score = logit if target_class == 1 else -logit

            features = activations[0]

            gradients = torch.autograd.grad(
                score, features
            )[0]

            weights = gradients.mean(
                dim=(2, 3), keepdim=True
            )

            heatmap = torch.relu(
                (weights * features).sum(dim=1, keepdim=True)
            )

            heatmap = F.interpolate(
                heatmap,
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )[0, 0]

            heatmap = heatmap.detach().cpu().numpy()
    finally:
        handle.remove()

    # Возвращение карты MSK к исходной ориентации
    if model_name == "msk":
        heatmap = heatmap.T

    heatmap -= heatmap.min()
    heatmap /= heatmap.max() + 1e-8


    original = pad_to_square(
        image.convert("L")
    ).resize(
        (224, 224),
        Image.Resampling.BILINEAR
    ).convert("RGB")

    original = np.array(original, dtype=np.float32)

    color = np.zeros_like(original)
    color[:, :, 0] = 255
    color[:, :, 1] = 255 * (1 - heatmap)

    alpha = (0.65 * heatmap)[:, :, None]

    overlay = original * (1 - alpha) + color * alpha

    return Image.fromarray(
        np.uint8(np.clip(overlay, 0, 255))
    )