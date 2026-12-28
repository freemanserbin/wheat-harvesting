import streamlit as st
import cv2
import os
import supervision as sv
from inference import get_model

# 1. Налаштування сторінки
st.set_page_config(page_title="AgroEye: Demo", layout="wide")
st.title("🌾 AgroEye: track the machines from a drone.")

# 2. Налаштування бокової панелі
st.sidebar.header("⚙️ AI settings")
conf_level = st.sidebar.slider(
    "Confidence level (%)", 
    min_value=5, 
    max_value=100, 
    value=40,  # Оптимальний старт для класу тракторів (38%)
    step=5
)

# 3. Ініціалізація моделі (get_model кешує ваги на ПК)
@st.cache_resource
def load_model():
    # Формат суворого ID: "назва-проєкту/номер-версії"
    model_id = "ss-wheat-harvesting/7" 
    my_api_key = st.secrets["ROBOFLOW_API_KEY"]
    # Бібліотека автоматично підтягне API ключ із налаштувань
   
    
    return get_model(model_id=model_id, api_key=my_api_key)

try:
    model = load_model()
    st.sidebar.success("✅ Model has been loaded through Inference!")
except Exception as e:
    st.sidebar.error(f"Model load error: {e}")
    model = None

# 4. Завантаження відео
video_file = st.file_uploader("Please select a video (MP4, AVI)", type=["mp4", "avi", "mov"])

if video_file is not None and model is not None:
     # 1. Додаємо повзунок швидкості в бокову панель
    st.sidebar.subheader("🚀 Processing speed optimizer")
    frame_skip = st.sidebar.slider(
        "Analyze each N frame", 
        min_value=1, max_value=30, value=5, step=1
    )

    # Записуємо файл локально для OpenCV
    video_path = "input_video.mp4"
    with open(video_path, "wb") as f:
        f.write(video_file.read())
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error("❌ OpenCV couldn't open the file.")
    else:
        st_frame = st.empty()  # Динамічний відеоплеєр
        st.info("Videoprocessing started...")
        
        # Ініціалізуємо інструменти Supervision для малювання
        box_annotator = sv.BoxAnnotator()
        label_annotator = sv.LabelAnnotator()
         # Створюємо лічильник кадрів та сховище для результатів
        frame_count = 0
        detections = None 
        predictions = []  # Зберігаємо сирі прогнози ШІ

        # Створюємо блоки для виведення статистики над відео
        st.subheader("📊 Vehicles number monitoring realtime")
        stats_container = st.empty()  # Динамічний контейнер для цифр


        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break  # Відео закінчилося

            frame_count += 1

             # Локальний виклик ШІ на кожен N-й кадр
            if frame_count % frame_skip == 0 or frame_count == 1:
                results = model.infer(frame, confidence=conf_level / 100)
                # Надійно дістаємо список передбачень ШІ з будь-якого формату відповіді inference
                if hasattr(results, 'predictions'):
                    predictions = results.predictions
                elif isinstance(results, list) and len(results) > 0 and hasattr(results[0], 'predictions'):
                    predictions = results[0].predictions
                elif isinstance(results, dict):
                    predictions = results.get('predictions', [])
                else:
                    predictions = getattr(results, 'predictions', [])

             # Словник для підрахунку класів на поточному кадрі
            current_stats = {}

            # РУЧНЕ МАЛЮВАННЯ РАМОК ЧЕРЕЗ OPENCV (100% надійність без збоїв версій)
            for pred in predictions:
                # Отримуємо дані об'єкта
                obj_class = pred.class_name if hasattr(pred, 'class_name') else pred.get('class', 'Unknown')
                confidence = pred.confidence if hasattr(pred, 'confidence') else pred.get('confidence', 0.0)
                
                # Рахуємо техніку для статистики
                current_stats[obj_class] = current_stats.get(obj_class, 0) + 1
                
                # Геометрія рамки
                x = pred.x if hasattr(pred, 'x') else pred.get('x', 0)
                y = pred.y if hasattr(pred, 'y') else pred.get('y', 0)
                w = pred.width if hasattr(pred, 'width') else pred.get('width', 0)
                h = pred.height if hasattr(pred, 'height') else pred.get('height', 0)
                
                x1, y1 = int(x - w / 2), int(y - h / 2)
                x2, y2 = int(x + w / 2), int(y + h / 2)
                
                # Малюємо яскраву зелену рамку
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

                # Додаємо підпис класу та впевненості ШІ
                label = f"{obj_class} ({int(confidence * 100)}%)"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # ДИНАМІЧНЕ ОНОВЛЕННЯ СТАТИСТИКИ
            # Створюємо красиві картки (метрики) над відео, які змінюються в реальному часі
            with stats_container.container():
                cols = st.columns(max(len(current_stats), 1))
                if len(current_stats) == 0:
                    st.markdown("*Nothing detected, try to decrease confidence level*")
                else:
                    for i, (classname, count) in enumerate(current_stats.items()):
                        with cols[i % len(cols)]:
                            st.metric(label=f"🚜 {classname.upper()}", value=count)

                
            # ФІНАЛЬНИЙ ЗАХИСТ: Перевіряємо, чи кадр не порожній, перед конвертацією кольору
            if frame is None or frame.size == 0:
                break
            
            # Виводимо кадр у Streamlit
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            st_frame.image(frame_rgb, channels="RGB", use_container_width=True)
       
           
                     
        cap.release()
        st.success("🎉 Video processing has been completed.")
        
        # Очищуємо диск від відео після завершення
        if os.path.exists(video_path):
            try:
                os.remove(video_path)
            except:
                pass
