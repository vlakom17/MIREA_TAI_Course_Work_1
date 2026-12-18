import json
from pathlib import Path
import torch
import torch.nn as nn
import timm
from timm.models.convnext import ConvNeXt

MODELS_DIR = Path(__file__).resolve().parent / 'models'

with open(MODELS_DIR / 'ensemble_config.json', 'r', encoding='utf-8') as file:
    CONFIG = json.load(file)

THRESHOLDS = {
    'convnext': CONFIG['convnext']['threshold'],
    'msk': CONFIG['msk_siglip']['threshold'],
    'ensemble': CONFIG['ensemble']['threshold']
}

ENSEMBLE_WEIGHTS = {
    'convnext': CONFIG['convnext']['weight'],
    'msk': CONFIG['msk_siglip']['weight']
}

THRESHOLD = THRESHOLDS['convnext']

class MSKSigLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ConvNeXt(
            in_chans=3,
            num_classes=0,
            global_pool='avg',
            depths=[3, 3, 27, 3],
            dims=[192, 384, 768, 1536],
            patch_size=4,
            kernel_sizes=7,
            conv_mlp=False,
            ls_init_value=1e-6,
            norm_eps=1e-6,
            head_norm_first=False,
            drop_path_rate=0.1
        )

        self.head = nn.Sequential(
            nn.Linear(1536, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        features = self.encoder(x)
        return self.head(features)

def load_convnext(path):
    model = timm.create_model(
        'convnext_tiny.fb_in1k',
        pretrained=False,
        num_classes=1
    )

    checkpoint = torch.load(
        path,
        map_location='cpu',
        weights_only=False
    )

    if 'state_dict' in checkpoint:
        state_dict = {
            key.removeprefix('model.'): value
            for key, value in checkpoint['state_dict'].items()
            if key.startswith('model.')
        }

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model

def load_msk(path):
    model = MSKSigLIP()

    checkpoint = torch.load(
        path,
        map_location='cpu',
        weights_only=True
    )

    model.encoder.load_state_dict(
        checkpoint['encoder_state_dict'],
        strict=True
    )

    model.head.load_state_dict(
        checkpoint['head_state_dict'],
        strict=True
    )

    model.eval()
    return model

def load_model(path, model_name='convnext'):
    if model_name == 'convnext':
        return load_convnext(path)

    if model_name == 'msk':
        return load_msk(path)

    raise ValueError(f'Неизвестная модель: {model_name}')

def get_probability(model, image_tensor):
    logits = model(image_tensor)

    return logits.float().sigmoid().item()

@torch.inference_mode()
def predict(model, image_tensor, model_name='convnext'):

    if model_name not in THRESHOLDS:
        raise ValueError(f'Неизвестная модель: {model_name}')

    threshold = THRESHOLDS[model_name]

    if model_name == 'ensemble':

        convnext_model, msk_model = model
        convnext_tensor, msk_tensor = image_tensor

        convnext_probability = get_probability(
            convnext_model,
            convnext_tensor
        )

        msk_probability = get_probability(
            msk_model,
            msk_tensor
        )

        probability = (
            ENSEMBLE_WEIGHTS['convnext'] * convnext_probability
            + ENSEMBLE_WEIGHTS['msk'] * msk_probability
        )

        components = {
            'convnext': convnext_probability,
            'msk': msk_probability
        }

    else:
        probability = get_probability(model, image_tensor)
        components = {
            model_name: probability
        }

    return {
        'class': (
            'Эрозия'
            if probability >= threshold
            else 'Нет эрозии'
        ),
        'normal': 1 - probability,
        'abnormal': probability,
        'threshold': threshold,
        'model': model_name,
        'components': components
    }