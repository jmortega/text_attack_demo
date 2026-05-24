#!/usr/bin/env python3
"""
setup_check.py
──────────────
Verifica e instala las dependencias necesarias para el proyecto.
Ejecutar una sola vez antes de lanzar main.py.
"""

import subprocess
import sys


def run(cmd):
    print(f"  ▶ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"    ⚠ STDERR: {result.stderr[:300]}")
    else:
        print(f"    ✔ OK")
    return result.returncode


def main():
    print("=" * 60)
    print("  Instalación de dependencias — TextAttack Demo")
    print("=" * 60)

    packages = [
        # textattack instala transformers, torch, etc.
        "textattack",
        # Versión compatible de transformers (por si textattack trae otra)
        "transformers>=4.20",
        # NLTK para WordNet / POS tagging
        "nltk",
        # numpy / tqdm vienen con textattack, pero por si acaso
        "numpy",
        "tqdm",
        # Requerido por TextFooler: similitud semántica con
        # Universal Sentence Encoder (USE) descargado desde TF Hub
        "tensorflow>=2.10.0",
        "tensorflow_hub>=0.12.0",
    ]

    print("\n[1/2] Instalando paquetes pip...\n")
    for pkg in packages:
        run(f"{sys.executable} -m pip install -q {pkg}")

    print("\n[2/2] Descargando recursos NLTK necesarios...\n")
    import nltk
    # Nota: NLTK >= 3.9 renombró averaged_perceptron_tagger
    # a averaged_perceptron_tagger_eng. Descargamos AMBOS para
    # cubrir cualquier versión instalada.
    for resource in [
        "wordnet",
        "omw-1.4",
        "averaged_perceptron_tagger",      # NLTK < 3.9
        "averaged_perceptron_tagger_eng",  # NLTK >= 3.9
        "universal_tagset",
        "stopwords",
        "punkt",
        "punkt_tab",
    ]:
        try:
            nltk.download(resource, quiet=True)
            print(f"  ✔ NLTK resource: {resource}")
        except Exception as e:
            print(f"  ⚠ {resource}: {e}")

    print("\n" + "=" * 60)
    print("  ✔ Instalación completada. Ejecuta: python main.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
