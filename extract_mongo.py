import os
from datetime import datetime
import pandas as pd
from pymongo import MongoClient
from dotenv import load_dotenv

# Cargar variables de entorno desde archivo .env (que irá en .gitignore)
load_dotenv()

def obtener_dataset_crm():
    """
    Ejecuta el pipeline de agregación en MongoDB Atlas para el Grupo 1
    y devuelve un DataFrame limpio listo para el preprocesamiento.
    """
    uri = os.getenv("MONGO_URI", "mongodb+srv://estudiante_taller:claseIA@cluster0.wrt7oj0.mongodb.net/")
    client = MongoClient(uri)
    db = client["ecommerce_taller"]
    
    # Fecha de corte para calcular la Recencia (puedes usar la fecha máxima de la BD o datetime.now())
    fecha_referencia = db.ordenes.find_one(sort=[("fecha_orden", -1)])["fecha_orden"]
    if isinstance(fecha_referencia, str):
        fecha_referencia = datetime.fromisoformat(fecha_referencia.replace("Z", "+00:00"))

    pipeline = [
        # 1. Filtrar órdenes válidas (excluir canceladas y asegurar integridad básica)
        {
            "$match": {
                "estado": {"$nin": ["Cancelada", "cancelada", "CANCELADA"]},
                "total_orden": {"$gt": 0}
            }
        },
        # 2. Normalizar campos antes de agrupar (manejo de nulos y tipos)
        {
            "$addFields": {
                "fecha_dt": {"$toDate": "$fecha_orden"},
                "tiene_promo": {
                    "$cond": [{"$gt": [{"$ifNull": ["$descuento_aplicado", 0]}, 0]}, 1, 0]
                },
                "tiene_resena": {
                    "$cond": [
                        {"$and": [
                            {"$ne": ["$resena", None]},
                            {"$ne": ["$resena", ""]}
                        ]}, 1, 0
                    ]
                },
                "es_app": {"$cond": [{"$eq": ["$canal_venta", "App"]}, 1, 0]},
                "es_web": {"$cond": [{"$eq": ["$canal_venta", "Web"]}, 1, 0]}
            }
        },
        # 3. Agrupación por cliente para construir RFM + Variables Comportamentales
        {
            "$group": {
                "_id": "$cliente_id",
                "ultima_compra": {"$max": "$fecha_dt"},
                "frecuencia": {"$sum": 1},
                "monetario_total": {"$sum": "$total_orden"},
                "ticket_promedio": {"$avg": "$total_orden"},
                "ordenes_con_promo": {"$sum": "$tiene_promo"},
                "ordenes_con_resena": {"$sum": "$tiene_resena"},
                "compras_app": {"$sum": "$es_app"},
                "compras_web": {"$sum": "$es_web"}
            }
        },
        # 4. Calcular métricas relativas (tasas y recencia en días)
        {
            "$addFields": {
                "recencia_dias": {
                    "$dateDiff": {
                        "startDate": "$ultima_compra",
                        "endDate": fecha_referencia,
                        "unit": "day"
                    }
                },
                "sensibilidad_promociones": {
                    "$divide": ["$ordenes_con_promo", "$frecuencia"]
                },
                "tasa_resenas": {
                    "$divide": ["$ordenes_con_resena", "$frecuencia"]
                },
                "ratio_canal_app": {
                    "$divide": ["$compras_app", "$frecuencia"]
                }
            }
        },
        # 5. Cruce ($lookup) con la colección 'clientes'
        {
            "$lookup": {
                "from": "clientes",
                "localField": "_id",
                "foreignField": "_id", # Ajustar a "cliente_id" si el campo en 'clientes' no es "_id"
                "as": "info_cliente"
            }
        },
        {
            "$unwind": {
                "path": "$info_cliente",
                "preserveNullAndEmptyArrays": True
            }
        },
        # 6. Proyección final limpia (tratando ciudades nulas)
        {
            "$project": {
                "_id": 0,
                "cliente_id": "$_id",
                "ciudad": {"$ifNull": ["$info_cliente.ciudad", "Sin_Registrar"]},
                "genero": {"$ifNull": ["$info_cliente.genero", "No_Especificado"]},
                "edad": {"$ifNull": ["$info_cliente.edad", -1]},
                "recencia_dias": 1,
                "frecuencia": 1,
                "monetario_total": {"$round": ["$monetario_total", 2]},
                "ticket_promedio": {"$round": ["$ticket_promedio", 2]},
                "sensibilidad_promociones": {"$round": ["$sensibilidad_promociones", 4]},
                "tasa_resenas": {"$round": ["$tasa_resenas", 4]},
                "ratio_canal_app": {"$round": ["$ratio_canal_app", 4]}
            }
        }
    ]

    resultados = list(db.ordenes.aggregate(pipeline))
    df = pd.DataFrame(resultados)
    return df

if __name__ == "__main__":
    df_clientes = obtener_dataset_crm()
    print(f"Registros extraídos: {len(df_clientes)}")
    print(df_clientes.head())