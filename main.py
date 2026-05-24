"""
=============================================================
  Simulando ataques adversarios con TextAttack
  Vulnerabilidades y defensas en PLN
  José Manuel Ortega — jose.manuelortega@owasp.org
=============================================================
"""

import sys
import textwrap

# ── Colores ANSI para terminal ────────────────────────────
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

BANNER = f"""
{RED}{BOLD}╔══════════════════════════════════════════════════════════════╗
║  Simulando ataques adversarios con TextAttack               ║
║  Vulnerabilidades y defensas en PLN                         ║
╚══════════════════════════════════════════════════════════════╝{RESET}
"""

MENU = f"""
{CYAN}{BOLD}── MENÚ PRINCIPAL ──────────────────────────────────────────{RESET}

  {YELLOW}[1]{RESET}  Cargar modelo BERT y clasificar texto (demostración base)
  {YELLOW}[2]{RESET}  Ataque TextFooler  (sustitución por embeddings semánticos)
  {YELLOW}[3]{RESET}  Ataque PWWS        (sustitución ponderada por WordNet)
  {YELLOW}[4]{RESET}  Ataque DeepWordBug (perturbación a nivel de caracteres)
  {YELLOW}[5]{RESET}  Aumentación de datos con WordNetAugmenter
  {YELLOW}[6]{RESET}  Aumentación de datos con Augmenter compuesto
  {YELLOW}[7]{RESET}  Estadísticas de ataque en lote (Attack Results table)
  {YELLOW}[0]{RESET}  Salir

{CYAN}────────────────────────────────────────────────────────────{RESET}
"""


def print_separator():
    print(f"\n{CYAN}{'─' * 64}{RESET}\n")


def wait():
    input(f"\n{YELLOW}[↵ Pulsa Enter para continuar...]{RESET}\n")


# ──────────────────────────────────────────────────────────
# 1.  Cargar modelo
# ──────────────────────────────────────────────────────────
def demo_cargar_modelo():
    print_separator()
    print(f"{BOLD}1. Carga del modelo BERT preentrenado (SST-2){RESET}\n")
    print(textwrap.dedent("""\
        Usamos 'textattack/bert-base-uncased-SST-2', un modelo BERT fine-tuned
        sobre Stanford Sentiment Treebank para clasificación binaria:
            • 0 → NEGATIVO
            • 1 → POSITIVO

        HuggingFaceModelWrapper estandariza la interfaz para que las rutinas
        de TextAttack puedan alimentar texto, tokenizarlo y obtener predicciones.
    """))

    from model_utils import load_model, predict
    print(f"{YELLOW}⏳ Cargando modelo...{RESET}")
    model_wrapper = load_model()
    print(f"{GREEN}✔ Modelo cargado correctamente.{RESET}\n")

    samples = [
        "This movie was absolutely fantastic and I loved every moment of it!",
        "The film was a complete disaster, terrible acting and boring plot.",
        "An average film, nothing special but not terrible either.",
    ]

    print(f"{BOLD}Predicciones con el texto original:{RESET}")
    for text in samples:
        label, score = predict(model_wrapper, text)
        color = GREEN if label == "POSITIVO" else RED
        print(f"  {color}[{label} {score:.0%}]{RESET}  {text[:70]}")

    return model_wrapper


# ──────────────────────────────────────────────────────────
# 2-4.  Ataques adversarios
# ──────────────────────────────────────────────────────────
def demo_ataque(attack_name: str, model_wrapper):
    from attack_utils import run_attack, ATTACK_DESCRIPTIONS

    print_separator()
    desc = ATTACK_DESCRIPTIONS[attack_name]
    print(f"{BOLD}{desc['title']}{RESET}\n")
    print(desc["description"])

    text_input = input(
        f"\n{YELLOW}Introduce el texto a atacar{RESET}\n"
        f"(Enter para usar el ejemplo por defecto): "
    ).strip()

    if not text_input:
        text_input = desc["default_text"]
        print(f"  → Usando: {CYAN}{text_input}{RESET}")

    label_str = input(
        f"\n{YELLOW}¿El texto es POSITIVO (1) o NEGATIVO (0)? [{desc['default_label']}]{RESET}: "
    ).strip()
    ground_truth = int(label_str) if label_str in ("0", "1") else desc["default_label"]

    print(f"\n{YELLOW}⏳ Ejecutando ataque '{attack_name}'... (puede tardar unos segundos){RESET}\n")
    run_attack(attack_name, model_wrapper, text_input, ground_truth)


# ──────────────────────────────────────────────────────────
# 5.  WordNetAugmenter
# ──────────────────────────────────────────────────────────
def demo_wordnet_augmenter():
    print_separator()
    print(f"{BOLD}5. Aumentación de datos con WordNetAugmenter{RESET}\n")
    print(textwrap.dedent("""\
        WordNetAugmenter usa WordNet como diccionario léxico para encontrar
        sinónimos y reemplazar palabras, manteniendo el significado semántico.

        Parámetros configurables:
          • pct_words_to_swap      → % máximo de palabras a reemplazar
          • transformations_per_example → nº de frases aumentadas por entrada
    """))

    from augmentation_utils import run_wordnet_augmenter
    text = input(
        f"{YELLOW}Introduce el texto a aumentar{RESET}\n"
        f"(Enter para usar ejemplo): "
    ).strip() or "The movie has an outstanding performance with brilliant actors."

    pct = input(f"\n{YELLOW}pct_words_to_swap [0.3]: {RESET}").strip()
    pct = float(pct) if pct else 0.3

    n = input(f"{YELLOW}transformations_per_example [3]: {RESET}").strip()
    n = int(n) if n else 3

    print(f"\n{YELLOW}⏳ Generando aumentaciones...{RESET}\n")
    run_wordnet_augmenter(text, pct_words_to_swap=pct, transformations_per_example=n)


# ──────────────────────────────────────────────────────────
# 6.  Augmenter compuesto
# ──────────────────────────────────────────────────────────
def demo_composite_augmenter():
    print_separator()
    print(f"{BOLD}6. Aumentación compuesta (CompositeTransformation){RESET}\n")
    print(textwrap.dedent("""\
        CompositeTransformation permite combinar múltiples transformaciones:
          • WordSwapRandomCharacterDeletion  → elimina caracteres aleatoriamente
          • WordSwapQWERTY                  → simula errores de teclado

        Útil para construir datasets más robustos y resistentes a typos.
    """))

    from augmentation_utils import run_composite_augmenter
    text = input(
        f"{YELLOW}Introduce el texto{RESET}\n(Enter para usar ejemplo): "
    ).strip() or "What I cannot create, I do not understand."

    pct = input(f"\n{YELLOW}pct_words_to_swap [0.4]: {RESET}").strip()
    pct = float(pct) if pct else 0.4

    n = input(f"{YELLOW}transformations_per_example [5]: {RESET}").strip()
    n = int(n) if n else 5

    print(f"\n{YELLOW}⏳ Generando aumentaciones compuestas...{RESET}\n")
    run_composite_augmenter(text, pct_words_to_swap=pct, transformations_per_example=n)


# ──────────────────────────────────────────────────────────
# 7.  Estadísticas de ataque en lote
# ──────────────────────────────────────────────────────────
def demo_attack_batch(model_wrapper):
    print_separator()
    print(f"{BOLD}7. Estadísticas de ataque en lote — Attack Results Table{RESET}\n")
    print(textwrap.dedent("""\
        Ejecuta el ataque elegido sobre un conjunto de ejemplos y calcula
        las métricas agregadas que aparecen en la tabla de la presentación:

          • Number of successful/failed/skipped attacks
          • Original accuracy         → precisión del modelo sin ataque
          • Accuracy under attack     → precisión tras el ataque
          • Attack success rate       → % de ataques que lograron engañar al modelo
          • Average perturbed word %  → % medio de palabras modificadas
          • Average num. words        → longitud media de los textos
          • Avg num queries           → consultas medias al modelo por ataque
    """))

    print(f"{YELLOW}Elige el tipo de ataque:{RESET}")
    print(f"  {YELLOW}[1]{RESET} TextFooler   {YELLOW}[2]{RESET} PWWS   {YELLOW}[3]{RESET} DeepWordBug")
    choice = input(f"\n{BOLD}Opción [1]: {RESET}").strip() or "1"
    attack_map = {"1": "TextFooler", "2": "PWWS", "3": "DeepWordBug"}
    attack_name = attack_map.get(choice, "TextFooler")

    n_str = input(
        f"\n{YELLOW}Número de ejemplos a atacar (1-10) [10]: {RESET}"
    ).strip()
    num_examples = int(n_str) if n_str.isdigit() and 1 <= int(n_str) <= 10 else 10

    print(f"\n{YELLOW}⏳ Ejecutando {attack_name} sobre {num_examples} ejemplos...{RESET}\n")

    from attack_utils import run_attack_batch
    run_attack_batch(attack_name, model_wrapper, num_examples)


# ──────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────
def main():
    print(BANNER)
    model_wrapper = None

    while True:
        print(MENU)
        choice = input(f"{BOLD}Elige una opción: {RESET}").strip()

        if choice == "0":
            print(f"\n{GREEN}¡Hasta luego!{RESET}\n")
            sys.exit(0)

        elif choice == "1":
            model_wrapper = demo_cargar_modelo()
            wait()

        elif choice in ("2", "3", "4"):
            if model_wrapper is None:
                print(f"\n{RED}⚠ Primero carga el modelo (opción 1).{RESET}")
                wait()
                continue
            attack_map = {"2": "TextFooler", "3": "PWWS", "4": "DeepWordBug"}
            demo_ataque(attack_map[choice], model_wrapper)
            wait()

        elif choice == "5":
            demo_wordnet_augmenter()
            wait()

        elif choice == "6":
            demo_composite_augmenter()
            wait()

        elif choice == "7":
            if model_wrapper is None:
                print(f"\n{RED}⚠ Primero carga el modelo (opción 1).{RESET}")
                wait()
                continue
            demo_attack_batch(model_wrapper)
            wait()

        else:
            print(f"\n{RED}Opción no válida. Intenta de nuevo.{RESET}")


if __name__ == "__main__":
    main()
