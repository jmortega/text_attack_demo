"""
augmentation_utils.py
─────────────────────
Demostración del módulo de aumentación de datos de TextAttack.

TextAttack ofrece la clase Augmenter para generar variaciones de texto
que pueden usarse para reentrenar el modelo y mejorar su robustez.

Clases usadas:
  • WordNetAugmenter          → sinónimos de WordNet
  • Augmenter (compuesto)     → CompositeTransformation con múltiples
                                transformaciones simultáneas
"""

CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def run_wordnet_augmenter(
    text: str,
    pct_words_to_swap: float = 0.3,
    transformations_per_example: int = 3,
):
    """
    WordNetAugmenter utiliza WordNet como diccionario léxico para:
      1. Identificar palabras candidatas (no stopwords, no entidades).
      2. Buscar sinónimos en WordNet.
      3. Reemplazar hasta pct_words_to_swap % de las palabras.
      4. Generar transformations_per_example versiones aumentadas.

    Parámetros:
        pct_words_to_swap        : fracción máxima de palabras a cambiar (0-1)
        transformations_per_example : número de frases generadas por entrada
    """
    from textattack.augmentation import WordNetAugmenter

    augmenter = WordNetAugmenter(
        pct_words_to_swap=pct_words_to_swap,
        transformations_per_example=transformations_per_example,
    )

    augmented = augmenter.augment(text)

    print(f"{BOLD}Texto original:{RESET}")
    print(f"  {CYAN}{text}{RESET}\n")
    print(f"{BOLD}Texto(s) aumentado(s) con WordNetAugmenter "
          f"(pct={pct_words_to_swap}, n={transformations_per_example}):{RESET}")
    for i, aug_text in enumerate(augmented, 1):
        # Resaltar palabras cambiadas
        orig_words = text.split()
        aug_words  = aug_text.split()
        highlighted = []
        for ow, aw in zip(orig_words, aug_words):
            if ow.lower() != aw.lower():
                highlighted.append(f"{GREEN}[[{aw}]]{RESET}")
            else:
                highlighted.append(aw)
        # Si las longitudes difieren, añadir el resto sin cambios
        if len(aug_words) > len(orig_words):
            highlighted += [f"{GREEN}[[{w}]]{RESET}" for w in aug_words[len(orig_words):]]
        print(f"  {i}. {' '.join(highlighted)}")

    print(f"\n{YELLOW}ℹ  Estos textos aumentados pueden añadirse al dataset de "
          f"entrenamiento para mejorar la robustez del modelo.{RESET}")


def run_composite_augmenter(
    text: str,
    pct_words_to_swap: float = 0.4,
    transformations_per_example: int = 5,
):
    """
    Augmenter compuesto que combina simultáneamente:
      • WordSwapRandomCharacterDeletion  → elimina un carácter de la palabra
      • WordSwapQWERTY                   → sustituye por tecla adyacente en QWERTY

    La clase CompositeTransformation aplica AMBAS transformaciones en cada paso,
    generando perturbaciones más agresivas similares a errores de escritura.

    Restricciones:
      • RepeatModification   → no modificar la misma posición dos veces
      • StopwordModification → no modificar stopwords (a, the, is, ...)

    Parámetros:
        pct_words_to_swap        : fracción máxima de palabras a perturbar
        transformations_per_example : número de ejemplos aumentados
    """
    from textattack.transformations import (
        WordSwapRandomCharacterDeletion,
        WordSwapQWERTY,
        CompositeTransformation,
    )
    from textattack.constraints.pre_transformation import (
        RepeatModification,
        StopwordModification,
    )
    from textattack.augmentation import Augmenter

    transformation = CompositeTransformation([
        WordSwapRandomCharacterDeletion(),
        WordSwapQWERTY(),
    ])

    constraints = [RepeatModification(), StopwordModification()]

    augmenter = Augmenter(
        transformation=transformation,
        constraints=constraints,
        pct_words_to_swap=pct_words_to_swap,
        transformations_per_example=transformations_per_example,
    )

    augmented = augmenter.augment(text)

    print(f"{BOLD}Texto original:{RESET}")
    print(f"  {CYAN}{text}{RESET}\n")
    print(f"{BOLD}Aumentaciones compuestas "
          f"(CharDeletion + QWERTY, pct={pct_words_to_swap}, n={transformations_per_example}):{RESET}")
    for i, aug_text in enumerate(augmented, 1):
        print(f"  {i}. {aug_text}")

    print(f"\n{YELLOW}ℹ  Estas perturbaciones simulan errores de tipeo (typos) y son "
          f"útiles para entrenar modelos robustos frente a texto ruidoso.{RESET}")
