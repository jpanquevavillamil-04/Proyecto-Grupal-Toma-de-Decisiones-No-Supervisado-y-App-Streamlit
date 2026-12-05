"""Extrae una fila por cliente con compras entregadas y total positivo."""

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient


FILTRO_COMPRAS = {
    "estado": {"$regex": r"^\s*entregada\s*$", "$options": "i"},
    "id_cliente": {"$exists": True, "$ne": None},
    "fecha_orden": {"$type": "date"},
    "total_orden": {"$gt": 0},
}


def precio_numerico(campo):
    # En Atlas los precios en texto tienen $ inicial y punto decimal.
    # $convert conserva números y devuelve null para textos como "gratis".
    return {
        "$convert": {
            "input": {
                "$cond": [
                    {"$eq": [{"$type": campo}, "string"]},
                    {"$let": {
                        "vars": {"texto": {"$trim": {"input": campo}}},
                        "in": {"$cond": [
                            {"$regexMatch": {"input": "$$texto", "regex": r"^\$"}},
                            {"$substrCP": ["$$texto", 1, {"$subtract": [{"$strLenCP": "$$texto"}, 1]}]},
                            "$$texto",
                        ]},
                    }},
                    campo,
                ]
            },
            "to": "double",
            "onError": None,
            "onNull": None,
        }
    }


def pipeline_clientes(fecha_corte):
    return [
        {"$match": FILTRO_COMPRAS},
        {"$project": {
            "id_cliente": 1, "fecha_orden": 1, "total_orden": 1, "items": 1,
            "tiempo_entrega_dias": 1,
            "canal": {"$toLower": {"$trim": {"input": {"$ifNull": ["$canal_venta", ""]}}}},
            "tiene_resena": {"$cond": [
                {"$and": [
                    {"$isNumber": "$resena.calificacion"},
                    {"$gte": ["$resena.calificacion", 1]},
                    {"$lte": ["$resena.calificacion", 5]},
                ]}, 1, 0,
            ]},
        }},
        # Desagrega los ítems para cruzar sus precios con el catálogo.
        {"$unwind": {"path": "$items", "preserveNullAndEmptyArrays": True}},
        {"$lookup": {
            "from": "productos", "localField": "items.id_producto",
            "foreignField": "_id", "as": "producto",
        }},
        {"$set": {
            "precio_unitario": precio_numerico("$items.precio_unit"),
            "precio_catalogo": precio_numerico({"$first": "$producto.precio_base"}),
        }},
        {"$set": {"item_comparable": {"$and": [
            {"$gt": ["$precio_unitario", 0]}, {"$gt": ["$precio_catalogo", 0]},
            {"$isNumber": "$items.cantidad"}, {"$gt": ["$items.cantidad", 0]},
        ]}}},
        # Restituye el nivel de orden antes de construir las variables de cliente.
        {"$group": {
            "_id": "$_id",
            "cliente_id": {"$first": "$id_cliente"},
            "fecha": {"$first": "$fecha_orden"},
            "total": {"$first": "$total_orden"},
            "canal": {"$first": "$canal"},
            "tiene_resena": {"$first": "$tiene_resena"},
            "dias_entrega": {"$first": "$tiempo_entrega_dias"},
            "items_no_comparables": {"$sum": {"$cond": ["$item_comparable", 0, 1]}},
            "total_pagado_items": {"$sum": {"$cond": [
                "$item_comparable", {"$multiply": ["$precio_unitario", "$items.cantidad"]}, 0,
            ]}},
            "total_catalogo_items": {"$sum": {"$cond": [
                "$item_comparable", {"$multiply": ["$precio_catalogo", "$items.cantidad"]}, 0,
            ]}},
        }},
        {"$set": {"orden_comparable": {"$eq": ["$items_no_comparables", 0]}}},
        {"$group": {
            "_id": "$cliente_id",
            "primera_compra": {"$min": "$fecha"},
            "ultima_compra": {"$max": "$fecha"},
            "frecuencia": {"$sum": 1},
            "monetario_total": {"$sum": "$total"},
            "ticket_promedio": {"$avg": "$total"},
            "ordenes_con_resena": {"$sum": "$tiene_resena"},
            "compras_mobile": {"$sum": {"$cond": [{"$eq": ["$canal", "mobile"]}, 1, 0]}},
            "compras_web": {"$sum": {"$cond": [{"$eq": ["$canal", "web"]}, 1, 0]}},
            "compras_store": {"$sum": {"$cond": [{"$eq": ["$canal", "store"]}, 1, 0]}},
            "entrega_promedio_dias": {"$avg": {"$cond": [
                {"$and": [{"$isNumber": "$dias_entrega"}, {"$gte": ["$dias_entrega", 0]}]},
                "$dias_entrega", None,
            ]}},
            "entregas_negativas": {"$sum": {"$cond": [
                {"$and": [{"$isNumber": "$dias_entrega"}, {"$lt": ["$dias_entrega", 0]}]}, 1, 0,
            ]}},
            "ordenes_comparables": {"$sum": {"$cond": ["$orden_comparable", 1, 0]}},
            "ordenes_bajo_catalogo": {"$sum": {"$cond": [
                {"$and": [
                    "$orden_comparable",
                    {"$lt": ["$total_pagado_items", {"$multiply": ["$total_catalogo_items", 0.95]}]},
                ]}, 1, 0,
            ]}},
        }},
        {"$lookup": {
            "from": "clientes", "localField": "_id", "foreignField": "_id", "as": "cliente",
        }},
        {"$unwind": {"path": "$cliente", "preserveNullAndEmptyArrays": True}},
        {"$project": {
            "_id": 0, "cliente_id": "$_id",
            "ciudad": {"$ifNull": ["$cliente.ciudad", None]},
            "segmento_previo": {"$ifNull": ["$cliente.segmento", None]},
            "primera_compra": 1, "ultima_compra": 1,
            "recencia_dias": {"$dateDiff": {
                "startDate": "$ultima_compra", "endDate": fecha_corte, "unit": "day",
            }},
            "frecuencia": 1,
            "monetario_total": {"$round": ["$monetario_total", 2]},
            "ticket_promedio": {"$round": ["$ticket_promedio", 2]},
            "tasa_resenas": {"$divide": ["$ordenes_con_resena", "$frecuencia"]},
            "frecuencia_mobile": {"$divide": ["$compras_mobile", "$frecuencia"]},
            "frecuencia_web": {"$divide": ["$compras_web", "$frecuencia"]},
            "frecuencia_store": {"$divide": ["$compras_store", "$frecuencia"]},
            "entrega_promedio_dias": 1, "entregas_negativas": 1,
            "cobertura_precio_catalogo": {"$divide": ["$ordenes_comparables", "$frecuencia"]},
            "tasa_bajo_precio_catalogo": {"$cond": [
                {"$gt": ["$ordenes_comparables", 0]},
                {"$divide": ["$ordenes_bajo_catalogo", "$ordenes_comparables"]},
                None,
            ]},
        }},
        {"$sort": {"cliente_id": 1}},
    ]


def obtener_dataset_crm():
    load_dotenv()
    uri = os.environ["MONGO_URI"]
    with MongoClient(uri, serverSelectionTimeoutMS=10000, timeoutMS=30000) as cliente:
        ordenes = cliente["ecommerce_taller"]["ordenes"]
        ultima = ordenes.find_one(
            FILTRO_COMPRAS, {"fecha_orden": 1}, sort=[("fecha_orden", -1)],
        )
        if ultima is None:
            return pd.DataFrame()
        return pd.DataFrame.from_records(ordenes.aggregate(pipeline_clientes(ultima["fecha_orden"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, help="Ruta opcional del CSV de clientes")
    salida = parser.parse_args().salida
    datos = obtener_dataset_crm()
    print(f"Clientes: {len(datos)}")
    if not datos.empty:
        print(f"Órdenes entregadas: {datos['frecuencia'].sum()}")
        if salida:
            salida.parent.mkdir(parents=True, exist_ok=True)
            datos.to_csv(salida, index=False)
