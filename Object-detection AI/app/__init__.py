# app/__init__.py

import os
from datetime import datetime
import logging  # Для настройки логгера Flask

from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
import torch  # Для проверки CUDA и работы с устройством
from ultralytics import YOLO  # Убедитесь, что пакет ultralytics установлен

from .config import Config  # Импортируем конфигурацию из локального файла config.py

# Инициализация расширений Flask
db = SQLAlchemy()
bcrypt = Bcrypt()
model = None  # Глобальная переменная для YOLO модели, инициализируется в create_app


def create_app(config_class=Config):
    """
    Фабрика для создания экземпляра приложения Flask.
    """
    global model  # Используем глобальную переменную model

    app = Flask(__name__)
    app.config.from_object(config_class)  # Загружаем конфигурацию из объекта

    # Настройка логгирования Flask
    if not app.debug and not app.testing:
        # В продакшене можно настроить более продвинутое логгирование (файлы, email и т.д.)
        app.logger.setLevel(logging.INFO)
    else:
        app.logger.setLevel(logging.DEBUG)  # Более подробные логи в режиме отладки

    app.logger.info("Flask application starting up...")

    # Инициализация расширений с приложением
    db.init_app(app)
    app.logger.debug("SQLAlchemy initialized.")
    bcrypt.init_app(app)
    app.logger.debug("Bcrypt initialized.")

    # --- Загрузка и настройка модели YOLO ---
    app.logger.info("--- YOLO Model Setup ---")
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    app.logger.info(f"PyTorch CUDA available: {torch.cuda.is_available()}. Determined device: '{device_str}'")

    if torch.cuda.is_available():
        try:
            app.logger.info(f"CUDA Device Count: {torch.cuda.device_count()}")
            app.logger.info(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
            app.logger.info(f"CUDA Version (PyTorch linked): {torch.version.cuda}")
            app.logger.info(f"cuDNN Version (PyTorch linked): {torch.backends.cudnn.version()}")
            torch.backends.cudnn.benchmark = True  # Может ускорить, если размеры входа не меняются сильно
        except Exception as e_cuda_info:
            app.logger.warning(f"Could not retrieve full CUDA device info: {e_cuda_info}")

    yolo_model_path_config = app.config.get('YOLO_MODEL_PATH',
                                            'yolov8n.pt')  # Получаем путь из конфига, по умолчанию yolov8n.pt
    model_loaded_successfully = False

    try:
        if os.path.exists(yolo_model_path_config):
            app.logger.info(f"Attempting to load YOLO model from local path: {yolo_model_path_config}")
            model = YOLO(yolo_model_path_config)  # YOLO сама определяет устройство при загрузке, если возможно
            app.logger.info(
                f"YOLO model loaded from {yolo_model_path_config}. Initial device: {model.device if model and hasattr(model, 'device') else 'Unknown'}")
            model_loaded_successfully = True
        else:
            app.logger.warning(
                f"Local YOLO model path '{yolo_model_path_config}' not found. Attempting to load default 'yolov8n.pt'.")
            # Если путь в конфиге не найден, пытаемся загрузить стандартную модель
            # Это также сработает, если YOLO_MODEL_PATH был 'yolov8n.pt' и его не было локально
            model = YOLO('yolov8s.pt')  # Попытка загрузить/скачать стандартную
            app.logger.info(
                f"Default YOLO model 'yolov8n.pt' loaded. Initial device: {model.device if model and hasattr(model, 'device') else 'Unknown'}")
            model_loaded_successfully = True

    except Exception as e_load:
        app.logger.error(f"FATAL: Could not load any YOLO model (local or default): {e_load}", exc_info=True)
        model = None  # Убеждаемся, что модель None, если загрузка провалилась

    if model_loaded_successfully and model is not None:
        try:
            app.logger.info(f"Attempting to move YOLO model to target device: '{device_str}'...")
            model.to(torch.device(device_str))  # Явно перемещаем на целевое устройство
            app.logger.info(f"YOLO model successfully moved/confirmed on device: {model.device}")

            # "Прогрев" модели для инициализации CUDA контекстов и оптимизаций
            app.logger.info(f"Warming up YOLO model on {model.device}...")
            # YOLOv8 может принимать различные типы входа. Для прогрева используем небольшой тензор.
            # Размер (1, 3, H, W). (320,320) или (224,224) достаточно для прогрева.
            # Если модель обучалась на определенном размере, можно использовать его, но для yolov8n это не так критично.
            dummy_input_tensor = torch.zeros(1, 3, 320, 320).to(model.device)
            _ = model(dummy_input_tensor, verbose=False)  # verbose=False, чтобы не было вывода от YOLO
            app.logger.info(f"YOLO model warmup complete on {model.device}.")
        except Exception as e_device_setup:
            app.logger.error(f"Error moving YOLO model to '{device_str}' or during warmup: {e_device_setup}",
                             exc_info=True)
            app.logger.warning(
                f"YOLO model might be running on CPU or a different device than intended ({model.device if model else 'None'}).")
            # Если перемещение на CUDA не удалось, модель может остаться на CPU или быть испорчена.
            # Можно попробовать загрузить CPU-only версию как fallback, если это критично.
            # model = YOLO('yolov8n.pt') # model.to('cpu') # Это уже должно быть сделано, если CUDA не доступна
    else:
        app.logger.critical(
            "CRITICAL: YOLO model is None after all loading attempts. Detection features will NOT work.")
    app.logger.info("--- YOLO Model Setup Complete ---")

    # --- Создание папок для загрузок ---
    try:
        upload_folder = app.config['UPLOAD_FOLDER']
        originals_folder = os.path.join(upload_folder, 'originals')
        os.makedirs(upload_folder, exist_ok=True)
        os.makedirs(originals_folder, exist_ok=True)
        app.logger.debug(f"Upload folder ensured: {upload_folder}")
        app.logger.debug(f"Originals folder ensured: {originals_folder}")
    except OSError as e_mkdir:
        app.logger.error(f"Could not create upload directories: {e_mkdir}", exc_info=True)
        # Это критическая ошибка, приложение может не работать без папок для загрузки

    # --- Регистрация блюпринтов ---
    from .routes import main_bp  # Импортируем блюпринт из routes.py
    app.register_blueprint(main_bp)
    app.logger.debug("Blueprint 'main_bp' registered.")

    # --- Отладочный вывод карты URL (полезно для проверки маршрутов) ---
    if app.debug:  # Выводить только в режиме отладки
        with app.app_context():  # Нужен контекст приложения для доступа к url_map
            app.logger.debug("---- REGISTERED URL RULES ----")
            rules_found_target = False  # Флаг для проверки конкретного маршрута
            for rule in app.url_map.iter_rules():
                # Убираем методы HEAD, OPTIONS из вывода для краткости, если их много
                methods = [m for m in rule.methods if m not in ('HEAD', 'OPTIONS')]
                app.logger.debug(f"Endpoint: {rule.endpoint:<30} Path: {rule.rule:<50} Methods: {methods}")
                if rule.endpoint == 'main.download_media_report':  # Пример проверки
                    rules_found_target = True
            if rules_found_target:
                app.logger.debug("INFO: Endpoint 'main.download_media_report' WAS found in url_map.")
            else:
                app.logger.warning(
                    "WARNING: Endpoint 'main.download_media_report' was NOT found in url_map (expected if defined).")
            app.logger.debug("------------------------------")

    # --- Импорт моделей SQLAlchemy ---
    # Это гарантирует, что SQLAlchemy знает о ваших моделях перед db.create_all()
    from . import models
    app.logger.debug("SQLAlchemy models imported.")

    # --- Контекст-процессор для шаблонов ---
    @app.context_processor
    def inject_now():
        return {'now': datetime.utcnow()}

    app.logger.debug("Context processor 'inject_now' registered.")

    # --- Создание таблиц БД ---
    # Это должно быть внутри app_context для приложений, созданных через фабрику
    with app.app_context():
        try:
            db.create_all()
            app.logger.info("Database tables created/ensured successfully.")
        except Exception as e_db:
            app.logger.error(f"Failed to create database tables: {e_db}", exc_info=True)
            # Это может быть критической ошибкой для работы приложения

    app.logger.info("Flask application initialized successfully.")
    return app