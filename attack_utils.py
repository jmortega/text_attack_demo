"""
attack_utils.py
───────────────
Configuración y ejecución de los ataques adversarios disponibles:

  • TextFooler  (Jin et al., 2019) — sustitución léxica por embeddings
  • PWWS        (Ren et al., 2019) — sustitución ponderada con WordNet
  • DeepWordBug (Gao et al., 2018) — perturbación a nivel de caracteres

Cada ataque sigue los 4 componentes de TextAttack:
    1. Goal function   → qué queremos lograr (cambiar la etiqueta)
    2. Constraints     → restricciones para mantener coherencia semántica
    3. Transformation  → cómo modificamos el texto
    4. Search method   → estrategia de búsqueda de la perturbación óptima
"""

import textwrap
import nltk

# ── Descarga silenciosa de recursos NLTK requeridos ───────
# NLTK >= 3.9 renombró averaged_perceptron_tagger
# a averaged_perceptron_tagger_eng. Descargamos ambos.
for _res in [
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
    "universal_tagset",
    "wordnet",
    "omw-1.4",
    "stopwords",
    "punkt",
    "punkt_tab",
]:
    nltk.download(_res, quiet=True)

RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

# ── Metadatos y textos de ejemplo por ataque ──────────────
ATTACK_DESCRIPTIONS = {
    "TextFooler": {
        "title": "2. Ataque TextFooler (Jin et al., 2019)",
        "description": textwrap.dedent("""\
            TextFooler busca el mínimo número de sustituciones léxicas para
            cambiar la predicción del modelo, manteniendo el significado semántico.

            Pasos internos:
              1. Identifica las palabras más influyentes en la predicción.
              2. Genera sinónimos candidatos usando embeddings de palabras.
              3. Filtra candidatos por similitud semántica (USE ≥ umbral).
              4. Selecciona el sustituto que cambia la etiqueta predicha.

            Componentes TextAttack:
              • Transformation : WordSwapEmbedding (max_candidates=50)
              • Constraints    : WordEmbeddingDistance + PartOfSpeech
              • Search method  : GreedyWordSwapWIR (delete)
              • Goal function  : UntargetedClassification
        """),
        "default_text": "This movie was absolutely fantastic and I loved every moment of it!",
        "default_label": 1,
    },
    "PWWS": {
        "title": "3. Ataque PWWS — Probability Weighted Word Saliency (Ren et al., 2019)",
        "description": textwrap.dedent("""\
            PWWS combina la importancia de cada palabra (saliency) con la
            probabilidad de éxito del sustituto para priorizar los reemplazos.

            Usa WordNet para obtener sinónimos y aplica Named Entity Recognition
            para evitar reemplazar entidades nombradas.

            Componentes TextAttack:
              • Transformation : WordSwapWordNet
              • Constraints    : PartOfSpeech
              • Search method  : GreedyWordSwapWIR (weighted-saliency)
              • Goal function  : UntargetedClassification
        """),
        "default_text": "The film had an incredible storyline with superb performances.",
        "default_label": 1,
    },
    "DeepWordBug": {
        "title": "4. Ataque DeepWordBug (Gao et al., 2018)",
        "description": textwrap.dedent("""\
            DeepWordBug introduce pequeñas perturbaciones a nivel de caracteres
            (inserción, eliminación, sustitución o transposición) para engañar
            al modelo sin que el humano note el cambio.

            Es especialmente eficaz contra modelos sensibles a typos que
            no han sido entrenados con datos ruidosos.

            Componentes TextAttack:
              • Transformation : CompositeTransformation(
                                   WordSwapNeighboringCharacterSwap,
                                   WordSwapRandomCharacterDeletion,
                                   WordSwapRandomCharacterInsertion,
                                   WordSwapRandomCharacterSubstitution)
              • Constraints    : LevenshteinEditDistance
              • Search method  : GreedyWordSwapWIR (delete)
              • Goal function  : UntargetedClassification
        """),
        # Frases cortas y ambiguas son mucho más vulnerables a DeepWordBug
        # porque BERT-SST2 depende de tokens individuales; una sola letra
        # errónea en una palabra clave puede romper el tokenizador.
        "default_text": "good story but quite slow and a bit boring at times",
        "default_label": 1,
        # Otros textos recomendados para la demo:
        # "not bad but could be much better overall"  → label 1, confianza media
        # "the plot was okay but felt very flat"      → label 1, confianza media
        # "it was decent enough to watch once"        → label 1, confianza media
    },
}


def _build_attack(attack_name: str, model_wrapper):
    """Construye el objeto Attack para el método solicitado."""
    if attack_name == "TextFooler":
        print(f"{YELLOW}ℹ  TextFooler usa el Universal Sentence Encoder (USE) via "
              f"tensorflow_hub.\n"
              f"   La primera ejecución descarga ~1 GB desde TF Hub — "
              f"puede tardar unos minutos.{RESET}\n")
        from textattack.attack_recipes import TextFoolerJin2019
        return TextFoolerJin2019.build(model_wrapper)

    elif attack_name == "PWWS":
        from textattack.attack_recipes import PWWSRen2019
        return PWWSRen2019.build(model_wrapper)

    elif attack_name == "DeepWordBug":
        from textattack.attack_recipes import DeepWordBugGao2018
        return DeepWordBugGao2018.build(model_wrapper)

    else:
        raise ValueError(f"Ataque desconocido: {attack_name}")


def run_attack(attack_name: str, model_wrapper, text_input: str, ground_truth: int):
    """
    Ejecuta el ataque sobre text_input con la etiqueta verdadera ground_truth.

    Flujo:
      1. attack.attack(text, label) → genera versiones modificadas iterativamente.
      2. Comprueba si alguna versión consigue cambiar la predicción del modelo.
      3. Imprime el resultado mostrando original vs adversarial y las etiquetas.
    """
    attack = _build_attack(attack_name, model_wrapper)

    result = attack.attack(text_input, ground_truth)

    _print_attack_result(result)


def _get_confidence(goal_fn_result):
    """
    Extrae la confianza (0-1) de la clase predicha desde un GoalFunctionResult.
    result.score en TextAttack es el score de la clase OBJETIVO del ataque
    (la incorrecta), no el de la clase predicha. Para mostrar la confianza
    real del modelo usamos el máximo de raw_output (softmax probabilities).
    """
    import numpy as np
    raw = goal_fn_result.raw_output  # numpy array shape (num_labels,)
    if raw is not None and hasattr(raw, '__len__'):
        return float(np.max(raw))
    # Fallback: usar score directamente
    return float(goal_fn_result.score)


def _print_attack_result(result):
    """Formatea e imprime el resultado del ataque."""
    from textattack.attack_results import (
        SuccessfulAttackResult,
        FailedAttackResult,
        SkippedAttackResult,
    )

    original_text  = result.original_result.attacked_text.text
    original_conf  = _get_confidence(result.original_result)
    original_label = int(result.original_result.output)

    label_names = {0: "NEGATIVO", 1: "POSITIVO"}

    print(f"{BOLD}── Resultado original ──────────────────────────────────{RESET}")
    print(f"  Texto   : {CYAN}{original_text[:120]}{RESET}")
    print(f"  Etiqueta: {YELLOW}{label_names.get(original_label, original_label)}"
          f" ({original_conf:.0%}){RESET}\n")

    if isinstance(result, SuccessfulAttackResult):
        adv_text  = result.perturbed_result.attacked_text.text
        adv_conf  = _get_confidence(result.perturbed_result)
        adv_label = int(result.perturbed_result.output)

        # Resaltar palabras cambiadas
        orig_words = original_text.split()
        adv_words  = adv_text.split()
        highlighted = []
        for ow, aw in zip(orig_words, adv_words):
            if ow.lower() != aw.lower():
                highlighted.append(f"{RED}[[{aw}]]{RESET}")
            else:
                highlighted.append(aw)
        adv_highlighted = " ".join(highlighted)

        print(f"{RED}{BOLD}⚠  ATAQUE EXITOSO{RESET}")
        print(f"{BOLD}── Texto adversario ────────────────────────────────────{RESET}")
        print(f"  Texto   : {adv_highlighted[:200]}")
        print(f"  Etiqueta: {RED}{label_names.get(adv_label, adv_label)}"
              f" ({adv_conf:.0%}){RESET}")
        print(f"\n  {YELLOW}Cambio: {label_names.get(original_label, original_label)}"
              f" → {label_names.get(adv_label, adv_label)}{RESET}")
        print(f"  Palabras modificadas : {result.perturbed_result.attacked_text.attack_attrs.get('modified_indices', set())}")

    elif isinstance(result, FailedAttackResult):
        print(f"{GREEN}{BOLD}✔  ATAQUE FALLIDO — el modelo es robusto para este ejemplo.{RESET}")

    elif isinstance(result, SkippedAttackResult):
        print(f"{YELLOW}⏩  Ejemplo omitido (el modelo ya predecía incorrectamente).{RESET}")

    print()


# ──────────────────────────────────────────────────────────
# Ataque en lote + tabla de estadísticas
# ──────────────────────────────────────────────────────────

# Dataset de 10 ejemplos integrado (extraído de SST-2)
# para no depender de conexión a HuggingFace en la demo.
DEMO_DATASET = [
    ("the film is a charming and often affecting journey",                          1),
    ("unflinchingly bleak and desperate",                                           0),
    ("allows us to hope that nolan is poised to embark on a major career",          1),
    ("the acting costumes music cinematography and sound are all astounding",        1),
    ("it is slow very very slow",                                                   0),
    ("a engrossing if not always satisfying film",                                  1),
    ("the film features splendid performances from the leads",                      1),
    ("the film is neither as funny nor as affecting as it should be",               0),
    ("it is the kind of film that makes you feel good just by watching it",         1),
    ("this is a disappointing and boring film with no redeeming qualities",         0),
]


def _print_stats_table(results: list):
    """
    Imprime la tabla de estadísticas al estilo de la presentación:

    +-------------------------------+--------+
    | Attack Results                |        |
    +-------------------------------+--------+
    | Number of successful attacks: | 8      |
    ...
    """
    from textattack.attack_results import SuccessfulAttackResult, FailedAttackResult

    n_total    = len(results)
    n_success  = sum(1 for r in results if isinstance(r, SuccessfulAttackResult))
    n_failed   = sum(1 for r in results if isinstance(r, FailedAttackResult))
    n_skipped  = n_total - n_success - n_failed

    # Precisión original: ejemplos en los que el modelo acertaba al inicio
    # (skipped = ya fallaba → no cuentan como correctos originalmente)
    n_originally_correct = n_success + n_failed
    orig_accuracy = (n_originally_correct / n_total * 100) if n_total else 0

    # Precisión bajo ataque: solo los failed resistieron
    accuracy_under_attack = (n_failed / n_total * 100) if n_total else 0

    # Tasa de éxito del ataque sobre los ejemplos atacables
    attack_success_rate = (
        n_success / n_originally_correct * 100 if n_originally_correct else 0
    )

    # Palabras perturbadas (solo ataques exitosos)
    perturbed_pcts = []
    words_per_input = []
    queries_list = []
    for r in results:
        if isinstance(r, SuccessfulAttackResult):
            orig_words = r.original_result.attacked_text.words
            modified   = r.perturbed_result.attacked_text.attack_attrs.get(
                             "modified_indices", set())
            n_words = len(orig_words) if orig_words else 1
            perturbed_pcts.append(len(modified) / n_words * 100)
            words_per_input.append(n_words)
            num_q = r.num_queries if hasattr(r, "num_queries") else 0
            queries_list.append(num_q)

    avg_perturbed = sum(perturbed_pcts) / len(perturbed_pcts) if perturbed_pcts else 0
    avg_words     = sum(words_per_input) / len(words_per_input) if words_per_input else 0
    avg_queries   = sum(queries_list) / len(queries_list) if queries_list else 0

    # ── Dibujar tabla ─────────────────────────────────────
    W1, W2 = 33, 8   # anchos de columna
    sep  = f"+{'-'*W1}+{'-'*W2}+"
    row  = lambda label, val: f"| {label:<{W1-2}} | {val:>{W2-2}} |"

    print(f"\n{BOLD}{CYAN}{sep}{RESET}")
    print(f"{BOLD}{CYAN}| {'Attack Results':<{W1-2}} | {'':>{W2-2}} |{RESET}")
    print(f"{BOLD}{CYAN}{sep}{RESET}")
    print(row("Number of successful attacks:",  str(n_success)))
    print(row("Number of failed attacks:",      str(n_failed)))
    print(row("Number of skipped attacks:",     str(n_skipped)))
    print(f"{sep}")
    print(row("Original accuracy:",             f"{orig_accuracy:.1f}%"))
    print(row("Accuracy under attack:",         f"{accuracy_under_attack:.1f}%"))
    print(row("Attack success rate:",           f"{attack_success_rate:.1f}%"))
    print(f"{sep}")
    print(row("Average perturbed word %:",      f"{avg_perturbed:.2f}%"))
    print(row("Average num. words per input:",  f"{avg_words:.1f}"))
    print(row("Avg num queries:",               f"{avg_queries:.1f}"))
    print(f"{sep}\n")

    # ── Interpretación breve ──────────────────────────────
    print(f"{BOLD}Interpretación:{RESET}")
    print(f"  • El modelo clasificó correctamente el {orig_accuracy:.0f}% de los ejemplos.")
    print(f"  • Bajo ataque, su precisión cayó al {accuracy_under_attack:.0f}%.")
    print(f"  • El atacante tuvo éxito en el {attack_success_rate:.0f}% de los intentos,")
    print(f"    modificando solo el {avg_perturbed:.1f}% de las palabras de media.")
    if avg_queries > 0:
        print(f"  • Cada ataque exitoso requirió ~{avg_queries:.0f} consultas al modelo.")
    print()


def run_attack_batch(attack_name: str, model_wrapper, num_examples: int = 10):
    """
    Ejecuta el ataque sobre un conjunto de ejemplos y muestra:
      1. El resultado individual de cada ejemplo (original → adversario).
      2. La tabla de estadísticas agregadas (Attack Results).

    Parámetros:
        attack_name  : "TextFooler", "PWWS" o "DeepWordBug"
        model_wrapper: HuggingFaceModelWrapper ya cargado
        num_examples : número de ejemplos del dataset a atacar (máx. 10)
    """
    from textattack.attack_results import SuccessfulAttackResult, FailedAttackResult

    attack   = _build_attack(attack_name, model_wrapper)
    dataset  = DEMO_DATASET[:num_examples]
    results  = []

    print(f"{BOLD}Atacando {len(dataset)} ejemplos con {attack_name}...{RESET}\n")

    for i, (text, label) in enumerate(dataset, 1):
        print(f"{CYAN}[{i}/{len(dataset)}]{RESET} {text[:70]}")
        try:
            result = attack.attack(text, label)
            results.append(result)
            if isinstance(result, SuccessfulAttackResult):
                adv = result.perturbed_result.attacked_text.text
                orig_conf = _get_confidence(result.original_result)
                adv_conf  = _get_confidence(result.perturbed_result)
                print(f"  {RED}✗ EXITOSO{RESET}  "
                      f"{orig_conf:.0%} → {adv_conf:.0%}  |  {adv[:60]}")
            elif isinstance(result, FailedAttackResult):
                conf = _get_confidence(result.original_result)
                print(f"  {GREEN}✔ FALLIDO{RESET}  modelo robusto ({conf:.0%})")
            else:
                print(f"  {YELLOW}⏩ OMITIDO{RESET}")
        except Exception as e:
            print(f"  {YELLOW}⚠ Error en ejemplo {i}: {e}{RESET}")

    print()
    _print_stats_table(results)

