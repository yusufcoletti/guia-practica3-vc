"""Convierte Guia_Practica3.md en los datos de la guía interactiva y genera index.html.

Uso:  python build.py <guia.md> <template.html> <salida.html> [--app]
--app añade lo necesario para publicarla como app web (GitHub Pages): manifiesto,
iconos y service worker para instalarla y usarla sin conexión.
"""
import json, re, sys
from pathlib import Path

md_path, tpl_path, out_path = map(Path, sys.argv[1:4])
APP = '--app' in sys.argv[4:]
APP_HEAD = '''<link rel="manifest" href="manifest.webmanifest">
<meta name="theme-color" media="(prefers-color-scheme: light)" content="#ffffff">
<meta name="theme-color" media="(prefers-color-scheme: dark)" content="#0e1116">
<link rel="icon" href="icons/icon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="icons/icon-192.png">'''
APP_SCRIPT = '''<script>
if ('serviceWorker' in navigator && location.protocol === 'https:') {
  addEventListener('load', () => navigator.serviceWorker.register('sw.js').catch(() => {}));
}
</script>'''
lines = md_path.read_text(encoding='utf-8').splitlines()

# --- 1) Trocear por H2 / H3 (sin mirar dentro de bloques de código) -------------
intro, sections, cur = [], [], None
in_fence = False
for ln in lines:
    if ln.startswith('```'):
        in_fence = not in_fence
    if not in_fence and ln.startswith('## '):
        cur = {'title': ln[3:].strip(), 'lines': []}
        sections.append(cur)
        continue
    (cur['lines'] if cur else intro).append(ln)

LINE_OF = {0: 'base', 2: 'base', 3: 'base', 10: 'base', 11: 'base', 1: 'teoria',
           4: 'ej1', 5: 'ej2', 6: 'ej2', 7: 'ej3', 8: 'ej4', 9: 'ej4'}
GROUP = {0: 'Normas', 1: 'Teoría', 2: 'fastai', 3: 'Útiles', 4: 'Ej. 1', 5: '2a', 6: '2b',
         7: 'Ej. 3', 8: '4A', 9: '4B', 10: 'Entrega', 11: 'Refs'}

COLAB = {
    '0.1': 'Ten abiertos los tres notebooks: P3_Ejs1y2_template, P3_Ej3_template y P3_Ej4_template.',
    '0.2': 'Añade al principio de cada notebook una celda de texto que declare el uso de IA.',
    '0.3': 'Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (T4).',
    '3': 'Celda nueva justo después de las funciones auxiliares de la plantilla, en los tres notebooks.',
    '4.1': 'P3_Ejs1y2 · sección «Ejercicio 1: BaseNet en CIFAR100».',
    '4.2': 'P3_Ejs1y2 · celda «CIFAR_100 = DataBlock(» (después de descargar y explorar CIFAR-100).',
    '4.3': 'P3_Ejs1y2 · celda «BaseNet = nn.Sequential(». Añade debajo una celda de texto con el cálculo de los ???.',
    '4.4': 'P3_Ejs1y2 · celda de texto después de la definición de BaseNet.',
    '4.5': 'P3_Ejs1y2 · celda «learn.summary()» y una celda nueva con desglose_parametros.',
    '4.6': 'P3_Ejs1y2 · celdas «learn = Learner(», «learn.summary()» y «learn.fit(».',
    '4.7': 'P3_Ejs1y2 · celda «# A CUBRIR» que sigue a «learn.fit(».',
    '4.8': 'P3_Ejs1y2 · celdas de texto de análisis, al final del apartado.',
    '4.9': 'P3_Ejs1y2 · sección «Comparando GPU y CPU». Cambia el entorno a CPU para la segunda parte.',
    '4.10': 'P3_Ejs1y2 · sección «Eliminando FC layers».',
    '5.1': 'P3_Ejs1y2 · sección «Ejercicio 2a». Crea una subsección por experimento.',
    '5.2': 'P3_Ejs1y2 · Ejercicio 2a · celda de texto con el plan de experimentos.',
    '5.3': 'P3_Ejs1y2 · Ejercicio 2a · primera celda de código.',
    '5.4': 'P3_Ejs1y2 · Ejercicio 2a · celda nueva con la función experimento.',
    '5.5': 'P3_Ejs1y2 · Ejercicio 2a · celda nueva con los bloques.',
    '5.6': 'P3_Ejs1y2 · Ejercicio 2a · subsecciones P1 y P2.',
    '5.7': 'P3_Ejs1y2 · Ejercicio 2a · subsecciones P3 y P4.',
    '5.8': 'P3_Ejs1y2 · Ejercicio 2a · subsecciones P6 y P7.',
    '5.9': 'P3_Ejs1y2 · Ejercicio 2a · subsección P8.',
    '5.10': 'P3_Ejs1y2 · Ejercicio 2a · subsección opcional P9.',
    '5.11': 'P3_Ejs1y2 · Ejercicio 2a · subsección «Modelo final».',
    '5.12': 'P3_Ejs1y2 · Ejercicio 2a · celdas de texto finales.',
    '6.1': 'P3_Ejs1y2 · sección «Ejercicio 2b».',
    '6.2': 'P3_Ejs1y2 · Ejercicio 2b · celda «# A CUBRIR».',
    '6.3': 'P3_Ejs1y2 · Ejercicio 2b · celdas nuevas debajo.',
    '7.1': 'P3_Ej3 · enunciado del Ejercicio 3.',
    '7.2': 'P3_Ej3 · celda «dtblk = DataBlock(» (después de label_func).',
    '7.3': 'P3_Ej3 · celda nueva antes de la sección 3.1.',
    '7.4': 'P3_Ej3 · sección 3.1 (la celda show_regression_predictions(learn1) ya está en la plantilla).',
    '7.5': 'P3_Ej3 · sección 3.2 y sus dos preguntas.',
    '7.6': 'P3_Ej3 · sección 3.3.',
    '7.7': 'P3_Ej3 · sección 3.4.',
    '7.8': 'P3_Ej3 · sección 3.5.',
    '7.9': 'P3_Ej3 · sección 3.6 (celda de texto).',
    '8.1': 'P3_Ej4 · enunciado del Ejercicio 4.',
    '8.2': 'P3_Ej4 · celdas «pet_classification = DataBlock(» y «custom_head_cls = nn.Sequential(».',
    '8.3': 'P3_Ej4 · sección 4.A.2. Define antes pet_binary_mask (paso 9.2).',
    '8.4': 'P3_Ej4 · sección 4.A.3 (celda de texto).',
    '8.5': 'P3_Ej4 · sección 4.A.4 (celda de texto).',
    '9.1': 'P3_Ej4 · sección 4.B, celda de texto.',
    '9.2': 'P3_Ej4 · celda «def pet_binary_mask(f):».',
    '9.3': 'P3_Ej4 · celda «pet_segmentation = DataBlock(».',
    '9.4': 'P3_Ej4 · celda nueva antes de crear el learner.',
    '9.5': 'P3_Ej4 · celda nueva con las métricas.',
    '9.6': 'P3_Ej4 · primera celda «# A COMPLETAR» después de la visualización de máscaras.',
    '9.7': 'P3_Ej4 · celda nueva de evaluación en test.',
    '9.8': 'P3_Ej4 · última celda «# A COMPLETAR».',
    '10.2': 'Repasa los tres notebooks antes de subirlos a PRADO.',
}
WIDGET_AFTER = {'1.2', '4.3'}


def clean(block):
    text = '\n'.join(block).strip('\n')
    text = re.sub(r'(\n\s*---\s*)+$', '', text)          # separadores al final
    return text.strip('\n')


steps = []
for sec in sections:
    m = re.match(r'(\d+)\.\s+(.*)', sec['title'])
    if not m:
        continue                                      # «Índice»
    n, sec_title = int(m.group(1)), m.group(2)
    pre, subs, curs, fence = [], [], None, False
    for ln in sec['lines']:
        if ln.startswith('```'):
            fence = not fence
        if not fence and ln.startswith('### '):
            curs = {'h': ln[4:].strip(), 'lines': []}
            subs.append(curs)
            continue
        (curs['lines'] if curs else pre).append(ln)
    if not subs:
        subs = [{'h': f'{n} {sec_title}', 'lines': pre}]
        pre = []
    for i, s in enumerate(subs):
        mm = re.match(r'(\d+(?:\.\d+)?)\s+(.*)', s['h'])
        num, title = (mm.group(1), mm.group(2)) if mm else (str(n), s['h'])
        body = clean(s['lines'])
        if i == 0 and clean(pre):
            body = clean(pre) + '\n\n' + body
        if num in WIDGET_AFTER:
            body += '\n\n<div class="widget" data-widget="capas"></div>\n'
        steps.append({'id': num.replace('.', '-'), 'num': num, 'title': title,
                      'section': sec_title, 'group': GROUP[n], 'line': LINE_OF[n],
                      'colab': COLAB.get(num, ''), 'md': body})

LINES = [
    ('base', 'Base', 'Normas, fastai, utilidades y entrega'),
    ('teoria', 'Teoría', 'Fundamentos teóricos'),
    ('ej1', 'Ej. 1', 'BaseNet en CIFAR-100 · 5 puntos'),
    ('ej2', 'Ej. 2', 'Mejoras y visualización · 4 + 1 puntos'),
    ('ej3', 'Ej. 3', 'ResNet50 y edad en radiografías · 5 puntos'),
    ('ej4', 'Ej. 4', 'DenseNet121, Grad-CAM y U-Net · 2 + 3 puntos'),
]
data = {'lines': [{'id': i, 'name': nm, 'desc': d, 'steps': [s for s in steps if s['line'] == i]}
                  for i, nm, d in LINES]}

blob = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c')
html = tpl_path.read_text(encoding='utf-8').replace('__DATA__', blob)
html = html.replace('<!--APP-HEAD-->\n', APP_HEAD + '\n' if APP else '')
html = html.replace('<!--APP-SCRIPT-->\n', APP_SCRIPT + '\n' if APP else '')
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(html, encoding='utf-8')
print('pasos:', len(steps), {l['id']: len(l['steps']) for l in data['lines']})
print('sin pista de Colab:', [s['num'] for s in steps if not s['colab']])
print('bytes:', len(html.encode('utf-8')))
