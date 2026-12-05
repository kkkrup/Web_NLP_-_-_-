
from pathlib import Path  # Работа с путями к файлам
from functools import lru_cache  # Кэширование загруженной модели
import joblib  # Загрузка обученной модели

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"  # Путь к модели


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)  # Загружаем модель


def predict(text):
    model = load_model()  # Получаем загруженную модель
    probabilities = model.predict_proba([text])[0]  # Получаем вероятности классов
    scores = {str(label): float(prob) for label, prob in zip(model.classes_, probabilities)}  # Сопоставляем классы и вероятности
    level = max(scores, key=scores.get)  # Определяем наиболее вероятный класс

    return {"level": level, "all_scores": scores}  # Возвращаем результат
