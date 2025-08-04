# Microbenchmark de modelos de embeddings para español

from sentence_transformers import SentenceTransformer, util
import openai
import numpy as np
import time
import json
import argparse
import sys
import os

# Configurar argumentos de línea de comandos
parser = argparse.ArgumentParser(
    description='🤖 Microbenchmark de modelos de embeddings para español',
    epilog='''
Ejemplos de uso:
  %(prog)s                                    Ejecutar con textos por defecto (solo resumen)
  %(prog)s -v                                 Ejecutar con resultados detallados por pregunta
  %(prog)s -t textos_ejemplo.json            Usar textos personalizados
  %(prog)s -t textos_ciberseguridad.json -v  Evaluar dominio específico con detalles
  %(prog)s -t textos.json --openai           Incluir modelos de OpenAI
  %(prog)s --help                            Mostrar esta ayuda

Archivos JSON disponibles:
  • textos_ejemplo.json      - Textos generales de conocimiento (6 pares)
  • textos_financiero.json   - Dominio financiero (5 pares)  
  • textos_ciberseguridad.json - Dominio ciberseguridad (2000 pares)

Modelos incluidos (13 modelos + OpenAI opcional):
  • Multilingües: MPNET, DistilBERT, LaBSE, E5 (small/base/large), MiniLM, BGE-M3
  • Específicos español: DistilRoBERTa, Similarity, Jina
  • Rápidos: MiniLM (all-MiniLM-L6-v2)
  • OpenAI: text-embedding-3-small (con --openai)

Formato JSON requerido:
  {
    "textos_prueba": [
      {"pregunta": "¿Tu pregunta?", "respuesta": "Tu respuesta"},
      {"pregunta": "¿Otra pregunta?", "respuesta": "Otra respuesta"}
    ]
  }

Para más información: https://github.com/AlbertoPinedo/RAG-microbenchmark
    ''',
    formatter_class=argparse.RawDescriptionHelpFormatter
)

parser.add_argument('--textos', '-t', 
                   metavar='ARCHIVO.json',
                   help='Archivo JSON con textos de prueba personalizados (opcional)',
                   default=None)

parser.add_argument('--openai', '-o',
                   help='Incluir modelos de OpenAI en la evaluación (requiere API key configurada)',
                   action='store_true')

parser.add_argument('--verbose', '-v',
                   help='Mostrar resultados detallados por pregunta (por defecto solo muestra resumen)',
                   action='store_true')

parser.add_argument('--version',
                   action='version',
                   version='RAG Microbenchmark v1.0.0 - Desarrollado por Alberto Pinedo')

args = parser.parse_args()

# Configurar OpenAI
USE_OPENAI = args.openai
openai.api_key = "sk-..."  # Solo necesario si USE_OPENAI = True

def cargar_textos_desde_json(archivo_json):
    """Carga textos de prueba desde un archivo JSON"""
    try:
        with open(archivo_json, 'r', encoding='utf-8') as f:
            data = json.load(f)
            textos = []
            for item in data['textos_prueba']:
                textos.append((item['pregunta'], item['respuesta']))
            print(f"✅ Cargados {len(textos)} pares de textos desde {archivo_json}")
            return textos
    except FileNotFoundError:
        print(f"❌ Error: No se encontró el archivo {archivo_json}")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"❌ Error: El archivo {archivo_json} no tiene formato JSON válido")
        sys.exit(1)
    except KeyError:
        print(f"❌ Error: El archivo {archivo_json} debe tener la estructura correcta")
        print("   Ejemplo: {'textos_prueba': [{'pregunta': '...', 'respuesta': '...'}, ...]}")
        sys.exit(1)

# Cargar textos de prueba
if args.textos:
    # Usar archivo JSON personalizado
    texts = cargar_textos_desde_json(args.textos)
else:
    # Usar textos por defecto
    print("📋 Usando textos de prueba por defecto")
    texts = [
        ("¿Cómo obtienen energía las plantas?", "Las plantas obtienen energía mediante la fotosíntesis."),
        ("¿Qué hizo Napoleón en 1804?", "Napoleón fue coronado emperador de Francia en 1804."),
        ("¿Cómo se propaga la luz?", "La luz se propaga en línea recta y a gran velocidad."),
        ("¿Qué es el sistema digestivo?", "Es el conjunto de órganos encargados de transformar los alimentos."),
    ]

# Modelos a comparar
print("🔧 Configurando modelos de evaluación...")
models = {
    # Modelos multilingües originales
    "multilingual-mpnet": SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),
    "distilbert-multilingual": SentenceTransformer("sentence-transformers/distiluse-base-multilingual-cased"),
    "labse": SentenceTransformer("sentence-transformers/LaBSE"),
    "multilingual-e5-small": SentenceTransformer("intfloat/multilingual-e5-small"),
    
    # Modelos multilingües adicionales
    "multilingual-minilm": SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
    "distilbert-multilingual-v2": SentenceTransformer("sentence-transformers/distiluse-base-multilingual-cased-v2"),
    "multilingual-e5-base": SentenceTransformer("intfloat/multilingual-e5-base"),
    "multilingual-e5-large": SentenceTransformer("intfloat/multilingual-e5-large"),
    
    # Modelos específicos para español
    "spanish-distilroberta": SentenceTransformer("sentence-transformers/paraphrase-spanish-distilroberta"),
    "spanish-similarity": SentenceTransformer("hiiamsid/sentence_similarity_spanish_es"),
    "jina-spanish": SentenceTransformer("jinaai/jina-embeddings-v2-base-es"),
    
    # Modelos de código abierto populares
    "bge-m3": SentenceTransformer("BAAI/bge-m3"),
    "all-minilm": SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"),
}

print(f"✅ Configurados {len(models)} modelos base")

if USE_OPENAI:
    models["text-embedding-3-small"] = None  # Será procesado aparte
    print("✅ Agregado modelo de OpenAI")

# Función para calcular similitud coseno
def cosine_sim(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Benchmark
results = {}

print(f"\n🚀 INICIANDO EVALUACIÓN DE MODELOS")
print("="*50)
print("📋 Nota: La primera vez que ejecutes este código, verás barras de progreso")
print("   descargando los modelos (~8-10GB total). Esto es normal y solo pasa una vez.")
print("   Los modelos se guardan localmente para futuras ejecuciones.")
print(f"   ⚡ Se evaluarán {len(models)} modelos diferentes\n")

for model_name, model in models.items():
    print(f"⚙️  Evaluando modelo: {model_name}")
    if "multilingual" in model_name.lower():
        print("   📥 Si es la primera vez, se descargará el modelo...")
    sims = []
    t0 = time.time()

    for query, answer in texts:
        if model_name.startswith("text-embedding"):
            # Nota: Este código usa la API antigua de OpenAI, actualizar si es necesario
            query_vec = openai.Embedding.create(input=query, model=model_name)["data"][0]["embedding"]
            answer_vec = openai.Embedding.create(input=answer, model=model_name)["data"][0]["embedding"]
        else:
            query_vec = model.encode(query)
            answer_vec = model.encode(answer)

        sim = cosine_sim(query_vec, answer_vec)
        sims.append(sim)

    t1 = time.time()
    avg_sim = sum(sims) / len(sims)
    results[model_name] = {"similaridades": sims, "promedio": avg_sim, "tiempo_seg": round(t1 - t0, 2)}
    print(f"   ✅ Completado en {round(t1 - t0, 2)} segundos")

# Mostrar resultados de manera comprensible
print("\n" + "="*60)
print("RESULTADOS DEL ANÁLISIS DE MODELOS DE INTELIGENCIA ARTIFICIAL")
print("="*60)
print("\n🔍 ¿Qué estamos midiendo?")
print("Estamos probando qué tan bien diferentes modelos de IA pueden")
print("entender que una pregunta y su respuesta están relacionadas.")
print("Los valores van de 0 (nada relacionado) a 1 (perfectamente relacionado).")

for name, data in results.items():
    print(f"\n📊 MODELO: {name.upper()}")
    print("-" * 50)
    
    # Explicar el modelo
    if "multilingual-mpnet" in name.lower():
        print("🌍 Modelo multilingüe MPNET - Excelente para español")
    elif "distilbert-multilingual" in name.lower():
        print("⚡ DistilBERT multilingüe - Rápido y eficiente")
    elif "labse" in name.lower():
        print("🗺️  LaBSE - Especializado en múltiples idiomas")
    elif "multilingual-e5-small" in name.lower():
        print("🔬 E5 multilingüe pequeño - Modelo de última generación")
    elif "multilingual-e5-base" in name.lower():
        print("🔬 E5 multilingüe base - Modelo de última generación (tamaño medio)")
    elif "multilingual-e5-large" in name.lower():
        print("🔬 E5 multilingüe grande - Modelo de última generación (máxima precisión)")
    elif "multilingual-minilm" in name.lower():
        print("⚡ MiniLM multilingüe - Versión compacta y rápida")
    elif "spanish-distilroberta" in name.lower():
        print("🇪🇸 DistilRoBERTa español - Especializado para español")
    elif "spanish-similarity" in name.lower():
        print("🇪🇸 Similitud español - Optimizado para similitud de oraciones en español")
    elif "jina-spanish" in name.lower():
        print("🇪🇸 Jina español - Modelo específico para español de Jina AI")
    elif "bge-m3" in name.lower():
        print("🚀 BGE-M3 - Modelo multilingüe de última generación muy popular")
    elif "all-minilm" in name.lower():
        print("⚡ MiniLM - Muy rápido (principalmente inglés)")
    elif "text-embedding" in name.lower():
        print("🤖 Este es el modelo de OpenAI (GPT)")
    
    print(f"\n⏱️  Tiempo de procesamiento: {data['tiempo_seg']} segundos")
    
    # Mostrar resultados individuales solo si verbose está activado
    if args.verbose:
        print(f"\n📈 Resultados detallados por pregunta:")
        
        for i, ((pregunta_original, _), sim) in enumerate(zip(texts, data['similaridades'])):
            # Crear una versión corta de la pregunta para mostrar
            pregunta_corta = pregunta_original
            if len(pregunta_corta) > 40:
                pregunta_corta = pregunta_corta[:37] + "..."
                
            sim_percent = round(sim * 100, 1)
            if sim >= 0.8:
                emoji = "🟢"
                calificacion = "Excelente"
            elif sim >= 0.6:
                emoji = "🟡"
                calificacion = "Bueno"
            elif sim >= 0.4:
                emoji = "🟠"
                calificacion = "Regular"
            else:
                emoji = "🔴"
                calificacion = "Malo"
                
            print(f"   {emoji} {pregunta_corta}: {sim_percent}% - {calificacion}")
    
    promedio_percent = round(data['promedio'] * 100, 1)
    print(f"\n🎯 PROMEDIO GENERAL: {promedio_percent}%")
    
    if data['promedio'] >= 0.8:
        interpretacion = "¡Excelente! Este modelo entiende muy bien el español."
    elif data['promedio'] >= 0.6:
        interpretacion = "Bueno. Este modelo funciona bien para la mayoría de casos."
    elif data['promedio'] >= 0.4:
        interpretacion = "Regular. Puede funcionar pero con limitaciones."
    else:
        interpretacion = "Malo. Este modelo no es recomendable para español."
    
    print(f"💡 Interpretación: {interpretacion}")

print(f"\n" + "="*60)
print("RESUMEN FINAL")
print("="*60)

if len(results) > 1:
    mejor_modelo = max(results.items(), key=lambda x: x[1]['promedio'])
    mas_rapido = min(results.items(), key=lambda x: x[1]['tiempo_seg'])
    
    print(f"🏆 Mejor precisión: {mejor_modelo[0]} ({round(mejor_modelo[1]['promedio']*100, 1)}%)")
    print(f"⚡ Más rápido: {mas_rapido[0]} ({mas_rapido[1]['tiempo_seg']} seg)")
else:
    modelo_name, modelo_data = list(results.items())[0]
    print(f"📋 Modelo evaluado: {modelo_name}")
    print(f"🎯 Precisión: {round(modelo_data['promedio']*100, 1)}%")
    print(f"⚡ Velocidad: {modelo_data['tiempo_seg']} segundos")

print(f"\n💭 Nota: Estos resultados te ayudan a elegir el mejor modelo")
print(f"para tu aplicación basándote en precisión y velocidad.")

# Tabla comparativa de todos los modelos
print(f"\n" + "="*80)
print("📊 TABLA COMPARATIVA DE TODOS LOS MODELOS")
print("="*80)

# Encabezado de la tabla
print(f"{'Modelo':<30} {'Precisión':<12} {'Velocidad':<12} {'Clasificación':<15}")
print("-" * 80)

# Ordenar modelos por precisión (mejor primero)
modelos_ordenados = sorted(results.items(), key=lambda x: x[1]['promedio'], reverse=True)

for i, (nombre, data) in enumerate(modelos_ordenados):
    # Acortar nombres largos para la tabla
    nombre_corto = nombre
    if len(nombre_corto) > 28:
        nombre_corto = nombre_corto[:25] + "..."
    
    precision = f"{round(data['promedio']*100, 1)}%"
    velocidad = f"{data['tiempo_seg']}s"
    
    # Determinar clasificación
    if data['promedio'] >= 0.8:
        clasificacion = "🟢 Excelente"
    elif data['promedio'] >= 0.6:
        clasificacion = "🟡 Bueno"
    elif data['promedio'] >= 0.4:
        clasificacion = "🟠 Regular"
    else:
        clasificacion = "🔴 Malo"
    
    # Agregar indicador de ranking
    if i == 0:
        ranking = "🥇"
    elif i == 1:
        ranking = "🥈" 
    elif i == 2:
        ranking = "🥉"
    else:
        ranking = f"{i+1}º"
    
    print(f"{ranking} {nombre_corto:<27} {precision:<12} {velocidad:<12} {clasificacion}")

# Estadísticas adicionales
if len(results) > 1:
    precisiones = [data['promedio'] for data in results.values()]
    tiempos = [data['tiempo_seg'] for data in results.values()]
    
    print(f"\n📈 Estadísticas generales:")
    print(f"   • Precisión promedio: {round(sum(precisiones)/len(precisiones)*100, 1)}%")
    print(f"   • Tiempo promedio: {round(sum(tiempos)/len(tiempos), 2)}s")
    print(f"   • Rango de precisión: {round(min(precisiones)*100, 1)}% - {round(max(precisiones)*100, 1)}%")
    print(f"   • Rango de velocidad: {min(tiempos)}s - {max(tiempos)}s")