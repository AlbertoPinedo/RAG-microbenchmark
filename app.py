# Microbenchmark de modelos de embeddings para español

from sentence_transformers import SentenceTransformer, util
import openai
import numpy as np
import time

# Configurar OpenAI si quieres probar Ada
USE_OPENAI = False  # Cambiar a True si tienes clave API
openai.api_key = "sk-..."  # Solo necesario si USE_OPENAI = True

# Textos de prueba
texts = [
    ("¿Cómo obtienen energía las plantas?", "Las plantas obtienen energía mediante la fotosíntesis."),
    ("¿Qué hizo Napoleón en 1804?", "Napoleón fue coronado emperador de Francia en 1804."),
    ("¿Cómo se propaga la luz?", "La luz se propaga en línea recta y a gran velocidad."),
    ("¿Qué es el sistema digestivo?", "Es el conjunto de órganos encargados de transformar los alimentos."),
]

# Modelos a comparar
models = {
    "multilingual-mpnet": SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),
}

if USE_OPENAI:
    models["text-embedding-3-small"] = None  # Será procesado aparte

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
print("   descargando los modelos (~1.1GB). Esto es normal y solo pasa una vez.")
print("   Los modelos se guardan localmente para futuras ejecuciones.\n")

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
    if "multilingual" in name.lower():
        print("🌍 Este modelo entiende múltiples idiomas, incluyendo español")
    elif "text-embedding" in name.lower():
        print("🤖 Este es el modelo de OpenAI (GPT)")
    
    print(f"\n⏱️  Tiempo de procesamiento: {data['tiempo_seg']} segundos")
    
    # Mostrar resultados individuales con explicación
    print(f"\n📈 Resultados por pregunta:")
    preguntas = [
        "Energía de las plantas",
        "Napoleón en 1804", 
        "Propagación de la luz",
        "Sistema digestivo"
    ]
    
    for i, (pregunta, sim) in enumerate(zip(preguntas, data['similaridades'])):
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
            
        print(f"   {emoji} {pregunta}: {sim_percent}% - {calificacion}")
    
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

print(f"\n" + "="*60)
print("ℹ️  INFORMACIÓN TÉCNICA")
print("="*60)
print("🔄 Los modelos se descargan solo la primera vez:")
print("   • Se guardan en ~/.cache/huggingface/hub/")
print("   • Las siguientes ejecuciones serán mucho más rápidas")
print("   • El modelo multilingual-mpnet pesa ~1.1GB")
print("   • El directorio se crea automáticamente en la primera descarga")
print("\n📁 Estructura del cache:")
print("   ~/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-mpnet-base-v2/")
print("   ├── blobs/          (archivos del modelo)")
print("   ├── refs/           (referencias)")
print("   └── snapshots/      (versiones específicas)")
print("\n✅ Ventajas del cache global:")
print("   • Compartido entre todos los proyectos")
print("   • Gestión automática de versiones")
print("   • Ubicación estándar del sistema")
print("\n⚠️  Si ves warnings sobre 'encoder_attention_mask', puedes ignorarlos.")
print("   Son avisos de deprecación que no afectan el funcionamiento.")
print("\n🗑️  Para liberar espacio: rm -rf ~/.cache/huggingface/")