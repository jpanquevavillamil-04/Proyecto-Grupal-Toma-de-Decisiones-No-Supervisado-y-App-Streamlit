"""Preparación reproducible de variables para la segmentación CRM."""

from decimal import Decimal
from numbers import Real
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def normalizar_texto(valor):
    if not isinstance(valor, str):
        return np.nan
    texto = unicodedata.normalize("NFKC", valor)
    texto = " ".join(texto.casefold().split())
    return np.nan if texto in {"", "null", "none", "nan", "n/a"} else texto


def convertir_numero(valor, decimal=".", miles=None):
    # MongoDB puede entregar importes como Decimal128.
    if hasattr(valor, "to_decimal"):
        valor = valor.to_decimal()
    if isinstance(valor, (bool, np.bool_)):
        return np.nan
    if isinstance(valor, (Real, Decimal)):
        try:
            return float(valor)
        except (ValueError, OverflowError):
            return np.nan
    if not isinstance(valor, str):
        return np.nan
    entero = r"[0-9]+"
    if miles is not None:
        agrupado = r"[0-9]{1,3}(?:" + re.escape(miles) + r"[0-9]{3})+"
        entero = rf"(?:{entero}|{agrupado})"
    patron = rf"[+-]?{entero}(?:{re.escape(decimal)}[0-9]+)?"
    texto = unicodedata.normalize("NFKC", valor).strip()
    if not re.fullmatch(patron, texto):
        return np.nan
    if miles is not None:
        texto = texto.replace(miles, "")
    return float(texto.replace(decimal, "."))


class LimpiezaCRM(TransformerMixin, BaseEstimator):
    """Valida el esquema y aplica las mismas reglas al entrenar y predecir."""

    def __init__(self, numericas, categoricas, formatos=None):
        self.numericas = numericas
        self.categoricas = categoricas
        self.formatos = formatos

    def fit(self, X, y=None):
        columnas = [*self.numericas, *self.categoricas]
        faltantes = sorted(set(columnas).difference(X.columns))
        if faltantes:
            raise ValueError(f"Faltan columnas requeridas: {faltantes}")
        self.columnas_ = columnas
        return self

    def transform(self, X):
        salida = pd.DataFrame(index=X.index)
        formatos = self.formatos or {}
        for nombre, (minimo, maximo) in self.numericas.items():
            formato = formatos.get(nombre, {})
            valores = X[nombre].map(lambda valor: convertir_numero(valor, **formato))
            validos = np.isfinite(valores)
            if minimo is not None:
                validos &= valores.ge(minimo)
            if maximo is not None:
                validos &= valores.le(maximo)
            salida[nombre] = valores.where(validos).astype(float)
        for nombre in self.categoricas:
            salida[nombre] = X[nombre].map(normalizar_texto).astype(object)
        return salida
