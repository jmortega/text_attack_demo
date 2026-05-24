"""
quick_demo.py
─────────────
Script de demostración autocontenido para presentaciones.
No requiere interacción del usuario — ejecuta todos los pasos
secuencialmente para mostrar el flujo completo en pantalla.

Ideal para proyectar en vivo: python quick_demo.py
"""

import time

RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def section(title):
    print(f"\n{CYAN}{BOLD}{'═'*64}{RESET}")
    print(f"{CYAN}{BOLD}  {title}{RESET}")
    print(f"{CYAN}{BOLD}{'═'*64}{RESET}\n")
    time.sleep(0.5)


# ─── PASO 1: Cargar modelo ────────────────────────────────
section("PASO 1 — Cargar modelo BERT (SST-2)")

from model_utils import load_model, predict

print(f"{YELLOW}⏳ Cargando textattack/bert-base-uncased-SST-2...{RESET}")
model_wrapper = load_model()
print(f"{GREEN}✔ Modelo cargado.{RESET}\n")

sample_texts = [
    ("This film was absolutely brilliant and touching.",       1),
    ("The movie was a complete waste of time and terrible.",   0),
    ("I have mixed feelings about this production.",           0),
]

print(f"{BOLD}Predicciones originales:{RESET}")
for text, _ in sample_texts:
    label, score = predict(model_wrapper, text)
    color = GREEN if label == "POSITIVO" else RED
    print(f"  {color}[{label} {score:.0%}]{RESET}  {text}")


# ─── PASO 2: Ataque TextFooler ────────────────────────────
section("PASO 2 — Ataque TextFooler")

from attack_utils import run_attack

TEXT_TO_ATTACK = "This film was absolutely brilliant and touching."
GROUND_TRUTH   = 1   # POSITIVO

print(f"{BOLD}Texto a atacar:{RESET} {CYAN}{TEXT_TO_ATTACK}{RESET}")
print(f"{BOLD}Etiqueta verdadera:{RESET} POSITIVO (1)\n")
print(f"{YELLOW}⏳ Ejecutando TextFooler...{RESET}\n")

run_attack("TextFooler", model_wrapper, TEXT_TO_ATTACK, GROUND_TRUTH)


# ─── PASO 3: Ataque PWWS ─────────────────────────────────
section("PASO 3 — Ataque PWWS")

TEXT_PWWS = "The story was deeply moving and emotionally powerful."
print(f"{BOLD}Texto:{RESET} {CYAN}{TEXT_PWWS}{RESET}\n")
print(f"{YELLOW}⏳ Ejecutando PWWS...{RESET}\n")

run_attack("PWWS", model_wrapper, TEXT_PWWS, 1)


# ─── PASO 4: Ataque DeepWordBug ───────────────────────────
section("PASO 4 — Ataque DeepWordBug (perturbación de caracteres)")

TEXT_BUG = "A wonderful and heartwarming performance from start to finish."
print(f"{BOLD}Texto:{RESET} {CYAN}{TEXT_BUG}{RESET}\n")
print(f"{YELLOW}⏳ Ejecutando DeepWordBug...{RESET}\n")

run_attack("DeepWordBug", model_wrapper, TEXT_BUG, 1)


# ─── PASO 5: WordNet Augmenter ────────────────────────────
section("PASO 5 — Aumentación con WordNetAugmenter")

from augmentation_utils import run_wordnet_augmenter

run_wordnet_augmenter(
    "The movie has an outstanding performance with brilliant actors.",
    pct_words_to_swap=0.3,
    transformations_per_example=4,
)


# ─── PASO 6: Augmenter compuesto ─────────────────────────
section("PASO 6 — Aumentación compuesta (typos)")

from augmentation_utils import run_composite_augmenter

run_composite_augmenter(
    "What I cannot create, I do not understand.",
    pct_words_to_swap=0.4,
    transformations_per_example=5,
)

print(f"\n{GREEN}{BOLD}✔ Demo completada. ¡Gracias!{RESET}\n")
