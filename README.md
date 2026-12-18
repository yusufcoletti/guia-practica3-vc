# Práctica 3 paso a paso

Guía interactiva para hacer la **Práctica 3 de Visión por Computador** (Universidad de Granada, curso 2026/27): deep learning con fastai y PyTorch. Está pensada para tenerla abierta al lado de Google Colab mientras se trabaja en los notebooks.

**Abrir la app:** https://yusufcoletti.github.io/guia-practica3-vc/

## Qué tiene

- **Mapa de metro:** una línea por bloque (Base, Teoría, Ej. 1, Ej. 2, Ej. 3, Ej. 4). Cada parada es un paso (69 en total) y se rellena al marcarlo como hecho.
- **En cada paso:** qué se pide, la teoría que lo justifica, el código comentado con botón **Copiar** y una pista de **en qué celda de Colab** va.
- **Calculadora de capas:** forma de salida y número de parámetros de una red capa a capa (pasos 1.2 y 4.3).
- **Notas por paso** y un panel **Mis notas** que las junta en Markdown para pegarlas en las celdas de análisis.
- **Buscador** por palabras (por ejemplo `ignore_index` o `Grad-CAM`) y **checklist de entrega** con casillas.
- Navegación con los botones Anterior / Siguiente o con las flechas ← → del teclado.

El progreso, las casillas y las notas se guardan **en tu navegador** (localStorage). No se envía nada a ningún servidor.

## Instalarla como app

Se puede instalar y usar **sin conexión** después de la primera visita:

- **Chrome o Edge (ordenador):** icono de instalar en la barra de direcciones, o menú ⋮ → *Instalar Práctica 3*.
- **Android:** menú ⋮ → *Añadir a pantalla de inicio*.
- **iPhone o iPad (Safari):** botón Compartir → *Añadir a pantalla de inicio*.

## Estructura del repositorio

| Ruta | Qué es |
|---|---|
| `index.html` | La app (generada; no se edita a mano) |
| `guia/Guia_Practica3.md` | La guía completa en Markdown: es la fuente de todo el contenido |
| `build/build.py`, `build/template.html` | Generador: trocea la guía en pasos y la inserta en la plantilla |
| `manifest.webmanifest`, `sw.js`, `icons/` | Lo necesario para instalarla como app y usarla sin conexión |

Para regenerar la app después de editar la guía:

```bash
python build/build.py guia/Guia_Practica3.md build/template.html index.html --app
```

Sin `--app` se genera la versión que se publica en claude.ai, que además incluye un recuadro para preguntar dudas a Claude sobre cada paso (esa función solo existe allí).

## Nota

Es una guía de estudio elaborada con ayuda de IA generativa (Claude) a partir del enunciado, las plantillas y la teoría de la asignatura. Explica el porqué de cada paso, pero el trabajo, la ejecución y el análisis de los notebooks son de cada estudiante. Si la usas, declara el uso de IA como piden las normas de la práctica.
