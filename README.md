# Semantic Image Retrieval

# Пошук Зображень за Текстом

Система знаходить зображення які найбільше відповідають опису порівнюючи embeddings тексту на зображення.

### Workflow

- реалізація пошуку зображень за текстовим запитом
- порівняння поушку за повним зображенням і кропом об'єкта
- оцінка за Precision@K + Recall@K
- порівняння впливу INT8-quantization на розмір моделі, inference speed та якості
- забезпечення версіонування та відтворення експериментів за допомогою DVC

### Датасет

- COCO 2017 (Common Objects in Context)
- включає понад 80 класів різних повсякденних обʼєктів
- обрані 500 зображень з val2017

### Підходи

1. **CLIP (Contrastive Language–Image Pre-training)** - модель навчена повʼязувати зображення і текстовий опис. При цьому підході модель порівнює повне зображення з текстовим описом, особливість моделі що може розпізнати обʼєкти на класах яких не була навчена _(zero-shot)_

- Модель отримує зображення з COCO dataset
- Генеруєм CLIP embeddings (text + img) для зображення
- Зберігаєм embeddings в FAISS index (структура даних яка допомагає швидко знайти потрібний embedding)
- Отримуєм відповідні зображення згідно з текстовим промптом.

2. **CLIP + Grounding DINO** - модель для виявлення обʼєктів на зображенні (bounding boxes). Особливість Grounding DINO в знаходженні обʼєктів на яких модель не тренувалась _(open-set object detection)_

- Модель отримує зображення з COCO dataset
- Знаходження вказаних за лейблами обʼєктів за допомогою Grounding DINO _["person",
  "bicycle",
  "car",
  "bird",
  "dog",
  "cat",
  "backpack"
  "ball",
  "bus",
  "food",
  "chair",
  "table",
  "house",
  "laptop"
  "bottle",
  "cup"]_
- Отримуєм кропи обʼєктів які отримали з bounding boxes
- Генеруєм CLIP embeddings (text + img) для зображення
- Зберігаєм embeddings в FAISS index (структура даних яка допомагає швидко знайти потрібний embedding)
- Отримуєм відповідні зображення згідно з текстовим промптом.

### Evaluation

Використовуєм labels: dog, cat, car, person, bicycle для оцінки

Метрики:

**Precision@K** - частка релевантних зображень серед перших K результатів.

**Recall@K** — частка знайдених релевантних зображень серед усіх релевантних зображень у вибірці.

### Results

**CLIP** - Precision@5 = 92% - Precision@10 = 80% - Recall@5 = 19.52% - Recall@10 = 32.84%

**Grounding DINO + CLIP** - Precision@5 = 64% - Precision@10 = 48% - Recall@5 = 12.24% - Recall@10 = 16.82%

![Retrieval Comparison](retrieval_comparison.png)

**Пояснення результатів**:

crops показали гірші результати через можливу втрату релевантної інформації (контексту), яка б була корисна для виявлення об'єкта за текстом

### INT8 Quantization

Static Post-Training Quantization (PTQ) до image encoder (CLIP)

Квантизація виконується після навчання моделі та не потребує повторного тренування

**Етапи квантизації**

1. Формування калібрувальної вибірки зі 128 зображень
2. Стратифікація зображень за яскравістю та контрастом
3. Експорт CLIP image encoder у формат FP32 ONNX.
4. Static INT8 Quantization із використанням MinMax Calibration.
5. Cтворення QDQ (Quantize–Dequantize) графа
6. Генерація embeddings та оцінювання якості пошуку на 500 зображеннях
7. Вимірювання inference speed за допомогою ONNX Runtime

_Text encoder залишався у форматі FP32_

### Quantization results

- Розмір image encoder зменшився на 74,62%
- Precision@5 знизився на 12%
- Precision@10 знизився на 4%
- Inference latency збільшилась

![Quantization Comparison](quantization/quantization_comparison.png)

Зменшений розмір моделі не прискорив inference

### Відтворюваність експериментів — DVC(Data Version Control)

використовується для версіонування даних, керування ML pipeline та відстеження результатів експериментів.

**Основний DVC pipeline включає**:

**detect** — виявлення об'єктів та генерація crops

**embed_crops** — генерація embeddings для crops та створення FAISS index

**evaluate** — генерація baseline embeddings, створення FAISS index та оцінювання якості пошуку

використовується для версіонування даних, керування ML pipeline та відстеження результатів експериментів.

**Основний DVC pipeline включає**:

1. download_dataset — завантаження COCO 2017.
2. detect — виявлення об'єктів та генерація crops.
3. embed_crops — генерація embeddings для crops та створення FAISS index.
4. evaluate — генерація baseline embeddings, створення FAISS index та оцінювання якості пошуку.

**params.yaml** - параметри експериментів
**dvc.yaml** - структура pipeline
**dvc.lock** — зафіксовані версії залежностей
**metrics.json** - результати оцінювання

_INT8 Quantization реалізована окремо в notebooks/quantization.ipynb та не входить до основного DVC pipeline_

### Демонстрація — Streamlit вебінтерфейс

1. Введення текстового запиту користувачем
2. Вибір кількості результатів пошуку (Top-K від 1 до 10)
3. Генерація текстових embeddings за допомогою CLIP
4. Семантичний пошук із використанням попередньо створених FAISS indexes
5. Одночасне відображення результатів двох підходів: Baseline CLIP та Grounding DINO + CLIP
6. Відображення позиції зображення в результатах пошуку (Rank) та оцінки схожості (Cosine Similarity Score)
7. Видалення дублікатів із результатів пошуку
8. Кешування моделі, індексів та metadata для зменшення повторних завантажень

Для вебінтерфейсу використовується CLIP та збережені FAISS індекси

### Використані технології

- Python
- PyTorch
- Hugging Face Transformers
- CLIP ViT-B/32
- Grounding DINO
- FAISS
- OpenCV
- NumPy, Pandas
- Matplotlib
- ONNX, ONNX Runtime
- Static INT8 Quantization
- DVC
- Git
- Jupyter Notebook

### Запуск проекту

1. Клонування репозиторію

`git clone https://github.com/annakompan/semantic_img_retrieval.git`

1. Встановлення залежностей

`pip install -r requirements-experiment.txt`

2. Запуск DVC Pipeline

Відтворення pipeline\* :

`dvc repro`

_Pipeline автоматично завантажує COCO 2017, генерує crops, embeddings, FAISS indexes та результати оцінювання_

Перегляд структури pipeline\* :

`dvc dag`

Перегляд метрик\* :

`dvc metrics show`

3. Відтворення INT8 Quantization (опціонально)

`jupyter notebook notebooks/quantization.ipynb`

_Квантизація виконується окремо. ONNX-моделі генеруються під час виконання notebook та не потрібні для запуску вебінтерфейсу_

4. Запуск вебінтерфейсу:

Після завантаження необхідних артефактів через DVC або виконання основного pipeline:

`streamlit run app.py`

Вебінтерфейс за замовчуванням доступний за localhost:8501
