```dockerfile
# Используем официальный образ Python
FROM python:3.11-slim

# Устанавливаем рабочую директорию
WORKDIR /app

# Копируем файл зависимостей и устанавливаем их
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем весь проект в контейнер
COPY . .

# Открываем порт 7860 (стандартный порт HuggingFace Spaces)
EXPOSE 7860

# Запускаем сервер
CMD ["uvicorn", "web.main:app", "--host", "0.0.0.0", "--port", "7860"]
