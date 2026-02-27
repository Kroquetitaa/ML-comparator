"""
🏆 COMPARADOR DE ALGORITMOS ML - scikit-learn
Naive Bayes vs Random Forest vs SVM
Clasificador de Sentimientos en Español
"""

from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import time

# ============================================================
# 📊 DATASET
# ============================================================

dataset = [
    # Positivos
    ("me encanta este producto es increíble", "positivo"),
    ("qué maravilla todo funciona perfecto", "positivo"),
    ("muy bueno me ha encantado recomiendo", "positivo"),
    ("excelente calidad súper contento con la compra", "positivo"),
    ("fantástico servicio rápido y eficiente", "positivo"),
    ("genial todo perfecto muy satisfecho", "positivo"),
    ("me ha gustado mucho buena relación calidad precio", "positivo"),
    ("increíble producto lo recomiendo sin duda", "positivo"),
    ("estoy muy feliz con mi compra gracias", "positivo"),
    ("perfecto llegó rápido y en buen estado", "positivo"),
    ("buenísimo superó mis expectativas", "positivo"),
    ("lo mejor que he comprado este año", "positivo"),
    ("calidad excepcional muy contento", "positivo"),
    ("funciona genial muy recomendable", "positivo"),
    ("producto de alta calidad muy satisfecho", "positivo"),
    ("increíble relación calidad precio totalmente recomendado", "positivo"),
    ("llegó antes de lo esperado y perfecto estado", "positivo"),
    ("muy contento con la compra repetiré sin duda", "positivo"),
    ("producto robusto y de calidad supera expectativas", "positivo"),
    ("atención al cliente excelente resolvieron todo rápido", "positivo"),

    # Negativos
    ("horrible producto no funciona para nada", "negativo"),
    ("muy malo no lo recomiendo pérdida de dinero", "negativo"),
    ("pésima calidad se rompió al primer uso", "negativo"),
    ("decepcionante no vale lo que cuesta", "negativo"),
    ("terrible experiencia nunca más compro aquí", "negativo"),
    ("muy mal servicio tardó semanas en llegar", "negativo"),
    ("no sirve para nada muy decepcionado", "negativo"),
    ("producto defectuoso llegó roto una vergüenza", "negativo"),
    ("pésimo no funciona como dicen mala compra", "negativo"),
    ("fatal calidad malísima no lo compréis", "negativo"),
    ("estafa total no merece ni una estrella", "negativo"),
    ("horrible experiencia servicio al cliente nulo", "negativo"),
    ("muy decepcionado calidad pésima no recomiendo", "negativo"),
    ("llegó tarde y en mal estado una pena", "negativo"),
    ("no vale la pena muy mal producto", "negativo"),
    ("roto desde el primer día una vergüenza total", "negativo"),
    ("tardó un mes en llegar y llegó defectuoso", "negativo"),
    ("atención al cliente pésima no resuelven nada", "negativo"),
    ("calidad malísima se deshace al primer uso", "negativo"),
    ("estafadores no envían lo que anuncian cuidado", "negativo"),
]

# ============================================================
# 🔧 PREPARAR DATOS
# ============================================================

textos = [d[0] for d in dataset]
etiquetas = [d[1] for d in dataset]

# TF-IDF: convierte texto en números que los modelos entienden
# (mejor que Bag of Words simple)
vectorizer = TfidfVectorizer(ngram_range=(1, 2))  # unigramas y bigramas
X = vectorizer.fit_transform(textos)

# Split 80% train / 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, etiquetas, test_size=0.2, random_state=42
)

# ============================================================
# 🧠 LOS 3 MODELOS
# ============================================================

modelos = {
    "🔵 Naive Bayes":    MultinomialNB(),
    "🌲 Random Forest":  RandomForestClassifier(n_estimators=100, random_state=42),
    "⚡ SVM":            SVC(kernel='linear', probability=True),
}

# ============================================================
# 🏆 COMPETICIÓN
# ============================================================

print("=" * 60)
print("🏆 COMPARADOR DE ALGORITMOS ML")
print("   Naive Bayes vs Random Forest vs SVM")
print("=" * 60 + "\n")

resultados = {}

for nombre, modelo in modelos.items():
    print(f"Entrenando {nombre}...")
    
    # Medir tiempo de entrenamiento
    inicio = time.time()
    modelo.fit(X_train, y_train)
    tiempo_train = (time.time() - inicio) * 1000
    
    # Predecir
    inicio = time.time()
    y_pred = modelo.predict(X_test)
    tiempo_pred = (time.time() - inicio) * 1000
    
    precision = accuracy_score(y_test, y_pred) * 100
    resultados[nombre] = precision
    
    print(f"  ✅ Precisión: {precision:.1f}%")
    print(f"  ⏱️  Entrenamiento: {tiempo_train:.1f}ms | Predicción: {tiempo_pred:.1f}ms")
    print(f"\n{classification_report(y_test, y_pred, zero_division=0)}")
    print("-" * 60 + "\n")

# ============================================================
# 🥇 GANADOR
# ============================================================

ganador = max(resultados, key=resultados.get)
print("=" * 60)
print("🥇 RESULTADOS FINALES")
print("=" * 60)
for nombre, prec in sorted(resultados.items(), key=lambda x: x[1], reverse=True):
    bar = "█" * int(prec / 5)
    print(f"  {nombre}: {bar} {prec:.1f}%")

print(f"\n🏆 GANADOR: {ganador} con {resultados[ganador]:.1f}%")

# ============================================================
# 🎮 DEMO CON FRASES NUEVAS
# ============================================================

print("\n" + "=" * 60)
print("🎮 DEMO - Los 3 modelos clasifican frases nuevas")
print("=" * 60 + "\n")

frases_demo = [
    "me encanta funciona increíblemente bien",
    "horrible no funciona es una estafa",
    "llegó tarde y completamente roto",
    "perfecto exactamente lo que necesitaba",
    "malísimo no lo recomiendo a nadie",
]

for frase in frases_demo:
    X_demo = vectorizer.transform([frase])
    print(f"📝 '{frase}'")
    for nombre, modelo in modelos.items():
        pred = modelo.predict(X_demo)[0]
        prob = modelo.predict_proba(X_demo)[0]
        clases = modelo.classes_
        confianza = max(prob) * 100
        emoji = "😊" if pred == "positivo" else "😠"
        print(f"   {nombre}: {emoji} {pred.upper()} ({confianza:.1f}%)")
    print()

# ============================================================
# 💡 EXPLICACIÓN
# ============================================================

print("=" * 60)
print("💡 ¿POR QUÉ CADA UNO FUNCIONA ASÍ?")
print("=" * 60)
print("""
🔵 Naive Bayes:
   Calcula probabilidades de cada palabra por clase.
   Muy rápido, funciona bien con poco texto.
   "Naive" porque asume que las palabras son independientes.

🌲 Random Forest:
   Crea 100 árboles de decisión y vota entre ellos.
   Más robusto, menos sensible al ruido.
   Tarda más pero generaliza mejor.

⚡ SVM (Support Vector Machine):
   Encuentra la línea que mejor separa las clases.
   Muy preciso con texto, especialmente con TF-IDF.
   El favorito histórico para clasificación de texto.
""")