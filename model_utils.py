"""
model_utils.py
──────────────
Carga del modelo BERT preentrenado y utilidades de predicción.

El modelo 'textattack/bert-base-uncased-SST-2' es un BERT fine-tuned
sobre el Stanford Sentiment Treebank (SST-2) para clasificación binaria:
    0 → NEGATIVO
    1 → POSITIVO
"""

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from textattack.models.wrappers import HuggingFaceModelWrapper

MODEL_NAME = "textattack/bert-base-uncased-SST-2"
LABELS = {0: "NEGATIVO", 1: "POSITIVO"}

_model_wrapper = None  # singleton


def load_model(model_name: str = MODEL_NAME) -> HuggingFaceModelWrapper:
    """
    Carga el modelo y el tokenizer desde HuggingFace Hub y los envuelve
    en HuggingFaceModelWrapper para que TextAttack pueda interactuar con él.

    HuggingFaceModelWrapper estandariza la interfaz del modelo:
      • Sabe cómo tokenizar texto de entrada.
      • Devuelve logits / probabilidades compatibles con las rutinas de ataque.
    """
    global _model_wrapper
    if _model_wrapper is not None:
        return _model_wrapper

    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    _model_wrapper = HuggingFaceModelWrapper(model, tokenizer)
    return _model_wrapper


def predict(model_wrapper: HuggingFaceModelWrapper, text: str):
    """
    Realiza una predicción sobre 'text' y devuelve (etiqueta_str, confianza).

    Internamente llama al modelo wrapper con una lista de strings:
      • model_wrapper([text]) → array de shape (1, num_labels)
    Luego aplica softmax y toma el argmax.
    """
    import torch
    import torch.nn.functional as F

    # El wrapper devuelve logits como numpy array
    import numpy as np
    logits = model_wrapper([text])             # shape (1, 2)
    logits_t = torch.tensor(logits)
    probs = F.softmax(logits_t, dim=-1).detach().numpy()[0]  # shape (2,)
    label_idx = int(np.argmax(probs))
    return LABELS[label_idx], float(probs[label_idx])
