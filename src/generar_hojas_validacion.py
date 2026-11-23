"""Genera las hojas de revisión visual de las máscaras (ROI) y la plantilla para anotar.

Toma una muestra estratificada (N imágenes por fuente x nivel, repartidas a lo largo de la
grabación, más algunas rechazadas por el detector) y crea en validacion_mascaras/:
  hojas_revision.pdf        una página por fuente x nivel, con el contorno de la ROI y el ID
  muestra_validacion.csv    la lista de la muestra (semilla fija: siempre la misma)
  plantilla_validacion.xlsx hoja para anotar (listas desplegables) + hoja Resumen con fórmulas

Uso:  python src/generar_hojas_validacion.py [--n 12] [--semilla 2026]
Después de anotar:  python src/resumir_validacion.py
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluar_generalizacion import CARAC_FORM, CARAC_OTRAS  # noqa: E402
from evaluar_generalizacion_relativas import _ruta  # noqa: E402
from roi_zona_clara import detectar_roi  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "validacion_mascaras"
DECISIONES = ["Correcta", "Incorrecta", "Dudosa"]
ERRORES = ["Sombra o reflejo incluido", "Objeto incluido", "Zona clara incompleta",
           "Incluye zona oscura", "Máscara fuera de la zona clara", "Otro"]
COLUMNAS_GRID = 4


def muestrear(n, semilla):
    form = pd.read_csv(CARAC_FORM)
    form["fuente"] = "Formazine"
    todo = pd.concat([form, pd.read_csv(CARAC_OTRAS)], ignore_index=True)
    rng = np.random.default_rng(semilla)
    filas = []
    for (fuente, nivel), g in todo.groupby(["fuente", "nivel_ntu"], sort=True):
        g = g.sort_values("frame").reset_index(drop=True)
        rech = g[~g.ok]
        k_rech = min(len(rech), max(1, n // 6)) if len(rech) else 0
        elegidas = [rech.iloc[i] for i in rng.choice(len(rech), k_rech, replace=False)] if k_rech else []
        ok = g[g.ok]
        k_ok = n - k_rech
        # repartir en k_ok tramos de la grabación y tomar uno al azar en cada uno
        cortes = np.linspace(0, len(ok), k_ok + 1).astype(int)
        for a, b in zip(cortes[:-1], cortes[1:]):
            if b > a:
                elegidas.append(ok.iloc[int(rng.integers(a, b))])
        sel = pd.DataFrame(elegidas).sort_values("frame")
        filas.append(sel[["fuente", "nivel_ntu", "archivo", "frame", "ok", "motivo"]])
    m = pd.concat(filas, ignore_index=True)
    m.insert(0, "id", [f"M{i:03d}" for i in range(1, len(m) + 1)])
    m["ruta"] = [str(_ruta(f, n_, a).relative_to(RAIZ)).replace("\\", "/")
                 for f, n_, a in zip(m.fuente, m.nivel_ntu, m.archivo)]
    return m


def dibujar_pagina(pdf, titulo, grupo, pagina, total):
    n = len(grupo)
    filas = int(np.ceil(n / COLUMNAS_GRID))
    fig, axs = plt.subplots(filas, COLUMNAS_GRID, figsize=(11.69, 8.27))  # A4 horizontal
    axs = np.atleast_2d(axs)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axs.ravel(), grupo.iterrows()):
        img = cv2.imread(str(RAIZ / r.ruta))
        if img is None:
            ax.text(0.5, 0.5, "no se pudo leer", ha="center")
            continue
        img = cv2.resize(img, (244, 244), interpolation=cv2.INTER_AREA)
        roi = detectar_roi(img)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        if roi.mascara is not None and roi.mascara.any():
            ax.contour(roi.mascara > 0, levels=[0.5], colors=["#00ff00" if roi.ok else "#ff9500"], linewidths=1.4)
        ax.set_title(f"{r.id}" + ("" if roi.ok else f"  RECHAZADA\n{roi.motivo}"), fontsize=9,
                     color="black" if roi.ok else "#c00000", pad=3)
    fig.suptitle(f"{titulo}   ·   página {pagina}/{total}   ·   contorno verde = ROI aceptada, "
                 f"naranja = rechazada", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    pdf.savefig(fig)
    plt.close(fig)


def crear_pdf(m, ruta):
    grupos = list(m.groupby(["fuente", "nivel_ntu"], sort=True))
    with PdfPages(ruta) as pdf:
        for i, ((fuente, nivel), g) in enumerate(grupos, 1):
            dibujar_pagina(pdf, f"{fuente} · {nivel:g} NTU", g, i, len(grupos))


def crear_xlsx(m, ruta):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Validación"
    cab = ["ID", "Fuente", "Nivel (NTU)", "Archivo", "Detector", "Decisión", "Tipo de error", "Observaciones"]
    ws.append(cab)
    for _, r in m.iterrows():
        ws.append([r.id, r.fuente, float(r.nivel_ntu), r.archivo,
                   "OK" if r.ok else f"RECHAZADA ({r.motivo})", None, None, None])
    n = len(m) + 1
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E79")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for col, w in zip("ABCDEFGH", (8, 14, 12, 18, 26, 14, 32, 40)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:H{n}"
    amarillo = PatternFill("solid", fgColor="FFF2CC")
    for fila in ws.iter_rows(min_row=2, max_row=n, min_col=6, max_col=8):
        for c in fila:
            c.fill = amarillo
    dv1 = DataValidation(type="list", formula1='"' + ",".join(DECISIONES) + '"', allow_blank=True,
                         showErrorMessage=True, errorTitle="Valor no válido", error="Elige de la lista.")
    dv2 = DataValidation(type="list", formula1='"' + ",".join(ERRORES) + '"', allow_blank=True)
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add(f"F2:F{n}")
    dv2.add(f"G2:G{n}")

    rs = wb.create_sheet("Resumen")
    V = f"Validación!$F$2:$F${n}"
    rs["A1"] = "Resumen de la validación visual (se actualiza solo)"
    rs["A1"].font = Font(bold=True, size=13)
    datos = [("Imágenes en la muestra", f"=COUNTA(Validación!$A$2:$A${n})"),
             ("Ya revisadas", f"=COUNTA({V})"),
             ("Correctas", f'=COUNTIF({V},"Correcta")'),
             ("Incorrectas", f'=COUNTIF({V},"Incorrecta")'),
             ("Dudosas", f'=COUNTIF({V},"Dudosa")'),
             ("% correctas (sin contar dudosas)", "=IF(B4+B5=0,\"\",B4/(B4+B5))"),
             ("% correctas (dudosas cuentan como no correctas)", "=IF(B3=0,\"\",B4/B3)")]
    for i, (a, f) in enumerate(datos, 2):
        rs[f"A{i}"], rs[f"B{i}"] = a, f
    rs["B7"].number_format = rs["B8"].number_format = "0.0%"
    rs["A10"] = "Por fuente y nivel"
    rs["A10"].font = Font(bold=True)
    rs.append(["Fuente", "Nivel (NTU)", "Revisadas", "Correctas", "Incorrectas", "Dudosas", "% correctas"])
    for c in rs[11]:
        c.font = Font(bold=True)
    fila = 12
    for (fuente, nivel), _ in m.groupby(["fuente", "nivel_ntu"], sort=True):
        crit = f"Validación!$B$2:$B${n},A{fila},Validación!$C$2:$C${n},B{fila}"
        rs.append([fuente, float(nivel),
                   f'=COUNTIFS({crit},{V},"<>")', f'=COUNTIFS({crit},{V},"Correcta")',
                   f'=COUNTIFS({crit},{V},"Incorrecta")', f'=COUNTIFS({crit},{V},"Dudosa")',
                   f'=IF(C{fila}=0,"",D{fila}/C{fila})'])
        rs[f"G{fila}"].number_format = "0.0%"
        fila += 1
    rs["A" + str(fila + 1)] = "Tipos de error"
    rs["A" + str(fila + 1)].font = Font(bold=True)
    for j, e in enumerate(ERRORES, fila + 2):
        rs[f"A{j}"] = e
        rs[f"B{j}"] = f'=COUNTIF(Validación!$G$2:$G${n},A{j})'
    rs.column_dimensions["A"].width = 40
    for col in "BCDEFG":
        rs.column_dimensions[col].width = 14

    ins = wb.create_sheet("Instrucciones")
    for t in ["1. Abre hojas_revision.pdf: cada página es un nivel de turbidez; cada imagen tiene un ID (M001...).",
              "2. Mira el contorno: VERDE = zona que el programa eligió; NARANJA = imagen que rechazó.",
              "3. En la hoja Validación, busca el ID y elige en 'Decisión':",
              "     Correcta   = el contorno queda dentro de la zona clara, sin sombras, reflejos ni objetos.",
              "     Incorrecta = incluye sombra/reflejo/objeto/zona oscura, o deja fuera gran parte de la zona clara.",
              "     Dudosa     = no estás seguro. No la fuerces.",
              "4. Si es Incorrecta, elige el 'Tipo de error'. Las imágenes RECHAZADAS: marca Correcta si el",
              "   rechazo estuvo justificado (la imagen de verdad es mala) e Incorrecta si era buena.",
              "5. Revisa con el mismo criterio todo el tiempo; no cambies la regla a mitad.",
              "6. Guarda y ejecuta:  python src/resumir_validacion.py   (calcula % e intervalo de confianza 95 %)."]:
        ins.append([t])
    ins.column_dimensions["A"].width = 110
    wb.move_sheet("Instrucciones", offset=-2)
    wb.active = 1
    wb.save(ruta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="imágenes por fuente x nivel (múltiplo de 4)")
    ap.add_argument("--semilla", type=int, default=2026)
    a = ap.parse_args()
    SALIDA.mkdir(exist_ok=True)
    m = muestrear(a.n, a.semilla)
    m.to_csv(SALIDA / "muestra_validacion.csv", index=False)
    crear_pdf(m, SALIDA / "hojas_revision.pdf")
    crear_xlsx(m, SALIDA / "plantilla_validacion.xlsx")
    print(f"{len(m)} imágenes en {m.groupby(['fuente', 'nivel_ntu']).ngroups} páginas | "
          f"rechazadas incluidas: {(~m.ok).sum()} | carpeta: {SALIDA}")


if __name__ == "__main__":
    main()
