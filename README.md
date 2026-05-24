# Simulando ataques adversarios con TextAttack
## Vulnerabilidades y defensas en PLN

> Demo de código para la presentación de **José Manuel Ortega** en Commit Conf 2026.  
> jose.manuelortega@owasp.org

---

## Estructura del proyecto

```
textattack_demo/
├── main.py               ← Menú interactivo principal
├── quick_demo.py         ← Demo autocontenida para proyectar en vivo
├── model_utils.py        ← Carga del modelo BERT + predicción
├── attack_utils.py       ← Ataques: TextFooler, PWWS, DeepWordBug
├── augmentation_utils.py ← WordNetAugmenter + Augmenter compuesto
├── setup_check.py        ← Instalación de dependencias
├── requirements.txt      ← Paquetes pip necesarios
└── README.md
```

---

## Instalación rápida

```bash
# 1. Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Instalar dependencias y descargar recursos NLTK
python setup_check.py

# 3. Lanzar la demo interactiva
python main.py

# O la demo autocontenida para presentaciones
python quick_demo.py
```

---

## Funcionalidades del menú

| Opción | Descripción |
|--------|-------------|
| **1** | Carga el modelo `textattack/bert-base-uncased-SST-2` y clasifica textos de ejemplo |
| **2** | **TextFooler** — sustituye palabras por embeddings semánticos similares |
| **3** | **PWWS** — sustitución ponderada usando WordNet y saliency de palabras |
| **4** | **DeepWordBug** — perturbaciones a nivel de caracteres (typos) |
| **5** | **WordNetAugmenter** — genera variantes de texto con sinónimos |
| **6** | **Augmenter compuesto** — combina CharDeletion + QWERTY para robustez |

---

## Conceptos clave

### Modelo
- **`textattack/bert-base-uncased-SST-2`**: BERT fine-tuned en Stanford Sentiment Treebank.
- **`HuggingFaceModelWrapper`**: envuelve el modelo para que TextAttack pueda interactuar con él de forma estándar.

### Ataques
Cada ataque se compone de 4 elementos en TextAttack:

```
1. Goal function  → cambiar la etiqueta predicha (UntargetedClassification)
2. Constraints    → restricciones semánticas/sintácticas
3. Transformation → cómo se modifica el texto (sustitución, typos…)
4. Search method  → estrategia para encontrar la perturbación mínima
```

### Interpretación de resultados
```
1 (100%) → 0 (100%)   → Ataque EXITOSO: el modelo cambió de Positivo a Negativo
1 (100%) → 1 (95%)    → Ataque FALLIDO: el modelo se mantuvo correcto
```

Las palabras modificadas se muestran entre `[[dobles corchetes]]`.

### Aumentación de datos
La aumentación genera nuevas frases de entrenamiento para hacer el modelo más robusto:
- **WordNetAugmenter**: reemplaza palabras por sinónimos léxicos.
- **Augmenter compuesto**: simula errores tipográficos (CharDeletion + QWERTY).

---

## Referencias

- TextAttack paper: https://arxiv.org/pdf/2005.05909
- Repositorio TextAttack: https://github.com/QData/TextAttack
- TextFooler: Jin et al. (2019) — *Is BERT Really Robust?*
- PWWS: Ren et al. (2019) — *Generating Natural Language Adversarial Examples*
- DeepWordBug: Gao et al. (2018) — *Black-box Generation of Adversarial Text Sequences*
