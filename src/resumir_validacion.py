"""Resume la validación visual de máscaras: % correctas con intervalo de Wilson al 95 %.

Uso:  python src/resumir_validacion.py [archivo.xlsx]
Lee validacion_mascaras/plantilla_validacion.xlsx (hoja 'Validación') y escribe
validacion_mascaras/resumen_validacion.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
XLSX = RAIZ / "validacion_mascaras" / "plantilla_validacion.xlsx"


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fila(nombre, g):
    n = int(g.Decisión.notna().sum())
    k = int((g.Decisión == "Correcta").sum())
    lo, hi = wilson(k, n)
    return {"grupo": nombre, "revisadas": n, "correctas": k,
            "incorrectas": int((g.Decisión == "Incorrecta").sum()),
            "dudosas": int((g.Decisión == "Dudosa").sum()),
            "pct_correctas": round(100 * k / n, 1) if n else np.nan,
            "IC95_inf": round(100 * lo, 1), "IC95_sup": round(100 * hi, 1)}


def main():
    ruta = Path(sys.argv[1]) if len(sys.argv) > 1 else XLSX
    df = pd.read_excel(ruta, sheet_name="Validación")
    if df.Decisión.notna().sum() == 0:
        sys.exit("Aún no hay decisiones anotadas en la columna 'Decisión'.")
    filas = [fila("TOTAL", df)]
    filas += [fila(f, g) for f, g in df.groupby("Fuente")]
    filas += [fila(f"{f} {n:g} NTU", g) for (f, n), g in df.groupby(["Fuente", "Nivel (NTU)"])]
    out = pd.DataFrame(filas)
    out.to_csv(ruta.parent / "resumen_validacion.csv", index=False)
    print(out.to_string(index=False))
    pend = int(df.Decisión.isna().sum())
    if pend:
        print(f"\nFaltan {pend} imágenes por revisar.")
    err = df[df.Decisión == "Incorrecta"]["Tipo de error"].value_counts()
    if len(err):
        print("\nTipos de error:\n" + err.to_string())
    t = filas[0]
    print(f"\nPara el informe: {t['correctas']} de {t['revisadas']} máscaras correctas "
          f"({t['pct_correctas']} %; IC 95 % {t['IC95_inf']}–{t['IC95_sup']} %).")


if __name__ == "__main__":
    main()
