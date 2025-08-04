# 🤖 RAG Microbenchmark - Evaluador de Modelos de Embeddings en Español

Un microbenchmark diseñado para evaluar y comparar la efectividad de diferentes modelos de embeddings para el procesamiento de texto en español. Esta herramienta es especialmente útil para desarrolladores que trabajan con sistemas RAG (Retrieval-Augmented Generation) y necesitan seleccionar el mejor modelo para su caso de uso.

## 🎯 ¿Para qué sirve?

Esta utilidad evalúa qué tan bien diferentes modelos de inteligencia artificial pueden:
- Entender la relación semántica entre preguntas y respuestas
- Procesar texto en español de manera efectiva
- Generar embeddings de calidad para sistemas RAG

**Casos de uso típicos:**
- Selección de modelos para chatbots en español
- Optimización de sistemas de búsqueda semántica
- Evaluación de rendimiento para aplicaciones RAG
- Comparación de modelos antes de producción

## 📊 ¿Qué mide?

El benchmark evalúa:

1. **Similitud Semántica**: Calcula la similitud coseno entre embeddings de preguntas y sus respuestas correspondientes
2. **Velocidad de Procesamiento**: Mide el tiempo de ejecución para cada modelo
3. **Calidad en Español**: Evalúa específicamente el rendimiento con contenido en español

### Escala de Evaluación
- **🟢 Excelente (80-100%)**: El modelo entiende perfectamente la relación
- **🟡 Bueno (60-79%)**: Funciona bien para la mayoría de casos
- **🟠 Regular (40-59%)**: Puede funcionar pero con limitaciones
- **🔴 Malo (0-39%)**: No recomendable para español

## 🚀 Instalación y Configuración

### Prerrequisitos
- Python 3.8 o superior
- Conexión a internet (para descarga inicial de modelos)
- Al menos 2GB de espacio libre (para cache de modelos)

### Instalación

1. **Clonar el repositorio**
```bash
git clone https://github.com/AlbertoPinedo/RAG-microbenchmark.git
cd RAG-microbenchmark
```

2. **Crear entorno virtual (recomendado)**
```bash
python -m venv venv
source venv/bin/activate  # En macOS/Linux
# o
venv\Scripts\activate     # En Windows
```

3. **Instalar dependencias**
```bash
pip install -r requirements.txt
```

## 🔧 Uso

### Ejecución Básica
```bash
# Usar textos de prueba por defecto
python app.py

# Usar textos personalizados desde archivo JSON
python app.py -t textos_ejemplo.json

# Usar textos personalizados (forma larga)
python app.py --textos mi_archivo.json

# Incluir modelos de OpenAI (requiere API key)
python app.py -t textos_ejemplo.json --openai
```

### Archivo de Textos Personalizado

El proyecto incluye archivos de ejemplo:
- `textos_ejemplo.json`: Textos generales de conocimiento
- `textos_financiero.json`: Textos específicos del dominio financiero

**Formato requerido:**
```json
{
  "textos_prueba": [
    {
      "pregunta": "¿Cómo obtienen energía las plantas?",
      "respuesta": "Las plantas obtienen energía mediante la fotosíntesis."
    },
    {
      "pregunta": "¿Qué hizo Napoleón en 1804?",
      "respuesta": "Napoleón fue coronado emperador de Francia en 1804."
    }
  ]
}
```

### Opciones de Línea de Comandos

| Opción | Forma Corta | Descripción |
|--------|-------------|-------------|
| `--textos` | `-t` | Archivo JSON con textos de prueba |
| `--openai` | `-o` | Incluir modelos de OpenAI en la evaluación |
| `--help` | `-h` | Mostrar ayuda |

### Primera Ejecución
⚠️ **Importante**: La primera vez que ejecutes el código, verás barras de progreso descargando los modelos (~1.1GB). Esto es normal y solo sucede una vez.

```
modules.json: 100%|████████████████| 229/229 [00:00<00:00, 611kB/s]
config_sentence_transformers.json: 100%|███████| 122/122 [00:00<00:00, 1.85MB/s]
model.safetensors: 100%|████████████| 1.11G/1.11G [00:15<00:00, 71.9MB/s]
```

### Ejecuciones Posteriores
Las siguientes ejecuciones serán mucho más rápidas ya que los modelos se cargan desde el cache local.

## 📋 Configuración

### Modelos Disponibles

**Por defecto:**
- `multilingual-mpnet`: Modelo multilingüe optimizado para español

**Opcional (requiere API key):**
- `text-embedding-3-small`: Modelo de OpenAI

### Configurar OpenAI (Opcional)
Para usar modelos de OpenAI:

1. **Obtener API key** de [OpenAI Platform](https://platform.openai.com/api-keys)

2. **Editar el archivo** `app.py`:
```python
openai.api_key = "tu-api-key-aquí"
```

3. **Ejecutar con flag OpenAI**:
```bash
python app.py --openai
```

### Crear Textos de Prueba Personalizados

1. **Crea un archivo JSON** con la estructura requerida:
```json
{
  "textos_prueba": [
    {
      "pregunta": "Tu pregunta específica del dominio",
      "respuesta": "La respuesta correspondiente"
    }
  ]
}
```

2. **Ejecuta el benchmark**:
```bash
python app.py -t tu_archivo.json
```

### Ejemplos de Dominios Específicos

**Dominio Médico (`textos_medico.json`):**
```json
{
  "textos_prueba": [
    {
      "pregunta": "¿Qué es la hipertensión?",
      "respuesta": "La hipertensión es la presión arterial elevada de forma crónica."
    }
  ]
}
```

**Dominio Legal (`textos_legal.json`):**
```json
{
  "textos_prueba": [
    {
      "pregunta": "¿Qué es un contrato?",
      "respuesta": "Un contrato es un acuerdo legal entre dos o más partes."
    }
  ]
}
```

## 📊 Interpretación de Resultados

### Ejemplo de Salida
```
🚀 INICIANDO EVALUACIÓN DE MODELOS
==================================================

⚙️  Evaluando modelo: multilingual-mpnet
   📥 Si es la primera vez, se descargará el modelo...
   ✅ Completado en 2.45 segundos

============================================================
RESULTADOS DEL ANÁLISIS DE MODELOS DE INTELIGENCIA ARTIFICIAL
============================================================

📊 MODELO: MULTILINGUAL-MPNET
--------------------------------------------------
🌍 Este modelo entiende múltiples idiomas, incluyendo español

⏱️  Tiempo de procesamiento: 2.45 segundos

📈 Resultados por pregunta:
   🟢 Energía de las plantas: 89.2% - Excelente
   🟢 Napoleón en 1804: 85.7% - Excelente
   🟢 Propagación de la luz: 87.1% - Excelente
   🟢 Sistema digestivo: 83.4% - Excelente

🎯 PROMEDIO GENERAL: 86.4%
💡 Interpretación: ¡Excelente! Este modelo entiende muy bien el español.
```

### Métricas Clave
- **Promedio General**: Efectividad global del modelo
- **Tiempo de procesamiento**: Velocidad de ejecución
- **Resultados por pregunta**: Rendimiento específico por caso de prueba

## 📁 Estructura del Proyecto

```
RAG-microbenchmark/
├── app.py                    # Script principal del benchmark
├── requirements.txt          # Dependencias de Python
├── README.md                # Esta documentación
├── textos_ejemplo.json      # Textos de prueba generales
├── textos_financiero.json   # Textos específicos del dominio financiero
└── ~/.cache/huggingface/hub/     # Cache de modelos (creado automáticamente)
    └── models--sentence-transformers--paraphrase-multilingual-mpnet-base-v2/
        ├── blobs/           # Archivos del modelo
        ├── refs/            # Referencias
        └── snapshots/       # Versiones específicas
```

## 🔧 Gestión de Modelos

### Ubicación de Cache
Los modelos se almacenan en: `~/.cache/huggingface/hub/`

### Liberar Espacio
Para eliminar todos los modelos descargados:
```bash
rm -rf ~/.cache/huggingface/
```

### Compartir Cache
El cache es compartido entre todos los proyectos que usen HuggingFace, lo que ahorra espacio y tiempo.

## ⚠️ Solución de Problemas

### Warnings Comunes
```
FutureWarning: `encoder_attention_mask` is deprecated and will be removed in version 4.55.0
```
**Solución**: Puedes ignorar estos warnings. Son avisos de deprecación que no afectan el funcionamiento.

### Errores de Memoria
Si encuentras errores de memoria:
1. Cierra otras aplicaciones
2. Reinicia Python
3. Considera usar un modelo más pequeño

### Problemas de Conexión
Si falla la descarga:
1. Verifica tu conexión a internet
2. Intenta ejecutar de nuevo (el progreso se mantiene)
3. Considera usar un proxy si estás en una red corporativa

## 🛠️ Personalización Avanzada

### Agregar Nuevos Modelos
```python
models = {
    "multilingual-mpnet": SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),
    "tu-modelo": SentenceTransformer("nombre-del-modelo"),
}
```

### Modificar Criterios de Evaluación
Puedes ajustar los umbrales de calificación en el código:
```python
if sim >= 0.8:          # Cambiar umbral para "Excelente"
    emoji = "🟢"
    calificacion = "Excelente"
```

### Exportar Resultados
Para guardar resultados en un archivo:
```python
import json
with open('resultados.json', 'w') as f:
    json.dump(results, f, indent=2)
```

## 📈 Casos de Uso Avanzados

### 1. Evaluación de Dominio Específico
```python
texts = [
    ("¿Qué es una hipoteca?", "Una hipoteca es un préstamo para comprar vivienda"),
    ("¿Cómo funciona la bolsa?", "La bolsa es un mercado de valores y acciones"),
    # Más ejemplos de tu dominio específico
]
```

### 2. Comparación de Múltiples Modelos
```python
models = {
    "multilingual-mpnet": SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),
    "distilbert-spanish": SentenceTransformer("sentence-transformers/distiluse-base-multilingual-cased"),
    "beto-spanish": SentenceTransformer("dccuchile/bert-base-spanish-wwm-uncased"),
}
```

### 3. Benchmark de Velocidad
Para evaluar solo velocidad con muchas iteraciones:
```python
import time
iterations = 1000
start_time = time.time()
for i in range(iterations):
    embeddings = model.encode(["texto de prueba"])
end_time = time.time()
print(f"Promedio por embedding: {(end_time - start_time) / iterations:.4f} segundos")
```

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:

1. Fork el repositorio
2. Crea una rama para tu feature (`git checkout -b feature/nueva-funcionalidad`)
3. Commit tus cambios (`git commit -am 'Agrega nueva funcionalidad'`)
4. Push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Crea un Pull Request

## 📝 Licencia

Este proyecto está bajo la licencia MIT. Ver el archivo `LICENSE` para más detalles.

## 🔗 Enlaces Útiles

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [HuggingFace Hub](https://huggingface.co/models)
- [OpenAI Embeddings API](https://platform.openai.com/docs/guides/embeddings)
- [RAG (Retrieval-Augmented Generation) Papers](https://arxiv.org/abs/2005.11401)

## 📞 Soporte

Si encuentras problemas o tienes preguntas:
1. Revisa la sección de [Solución de Problemas](#⚠️-solución-de-problemas)
2. Busca en los [Issues](https://github.com/AlbertoPinedo/RAG-microbenchmark/issues) existentes
3. Crea un nuevo Issue con detalles del problema

---

**Desarrollado por:** Alberto Pinedo  
**Versión:** 1.0.0  
**Última actualización:** Agosto 2025
