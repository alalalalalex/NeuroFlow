# 🧠 NeuroFlow

**Declarative Neural Network Development Language**

[![PyPI version](https://badge.fury.io/py/neuroflow.svg)](https://badge.fury.io/py/neuroflow)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

NeuroFlow — это язык программирования для нейронных сетей, который делает разработку простой, интерактивной и прозрачной.

## ✨ Особенности

- 📝 **Декларативный синтаксис** — описывайте архитектуру, а не классы
- 🔍 **LayerLens** — встроенный мониторинг весов и градиентов
- 🎛️ **AutoTune** — автоматический подбор гиперпараметров
- 🚀 **PolyDeploy** — экспорт в ONNX, TFLite, C++ одной командой
- 📊 **LiveGraph** — визуализация архитектуры в реальном времени
- 💻 **Jupyter Kernel** — интерактивная разработка в ноутбуках

## 🚀 Быстрый старт

### Установка

```bash
pip install neuroflow
# NeuroFlow
Все функции нейросетей встроены в язык
Давай спроектируем концептуальный язык, который назовем **NeuroFlow**.

Его главная философия: **«Описывай поток данных, а не классы»**. В отличие от Python + PyTorch/TensorFlow, где нужно импортировать библиотеки, создавать классы моделей и писать циклы обучения, NeuroFlow будет декларативным и минималистичным.

---

# Язык программирования: NeuroFlow

### 1. Основные принципы
*   **Нет импортов:** Все функции нейросетей встроены в язык.
*   **Типизация тензоров:** Язык автоматически отслеживает форму данных (shape).
*   **Поточный синтаксис:** Оператор `->` обозначает передачу данных в следующий слой.
*   **Встроенное обучение:** Команда `train` является частью синтаксиса, а не методом объекта.

### 2. Синтаксис (Hello World для MNIST)

Давай посмотрим, как выглядит классическая задача классификации цифр на NeuroFlow:

```neuroflow
# 1. Определение входных данных
input image [28, 28]
input label [10]

# 2. Архитектура сети (Поток данных)
# Данные текут сверху вниз
model DigitRecognizer {
    x = flatten(image)          # Превращаем 28x28 в вектор 784
    h1 = dense(x, 128) -> relu  # Слой на 128 нейронов + активация
    h2 = dense(h1, 64) -> relu  # Слой на 64 нейрона
    out = dense(h2, 10) -> softmax # Выходной слой (вероятности)
}

# 3. Конфигурация обучения
config {
    loss: crossentropy      # Функция потерь
    optimizer: adam(lr=0.001) # Оптимизатор
    epochs: 10
    batch: 32
}

# 4. Запуск
train DigitRecognizer with (image, label) using config
save DigitRecognizer to "model.nf"

# 5. Инференс (Предсказание)
new_image = load("test.png")
prediction = predict DigitRecognizer with new_image
print(prediction)
```

### 3. Ключевые конструкции языка

#### Объявление слоев
Вместо создания объектов, мы вызываем функции, которые возвращают тензоры.
*   `dense(input, units)` — полносвязный слой.
*   `conv(input, filters, kernel)` — сверточный слой.
*   `lstm(input, units)` — рекуррентный слой.
*   `dropout(input, rate)` — регуляризация.

#### Активации
Активация «приклеивается» к слою через стрелку `->`.
*   `layer -> relu`
*   `layer -> sigmoid`
*   `layer -> tanh`

#### Ветвление (для сложных архитектур)
NeuroFlow поддерживает остаточные связи (ResNet) и параллельные ветки:

```neuroflow
model ResBlock {
    x = input
    # Основная ветка
    y = dense(x, 64) -> relu
    y = dense(y, 64)
    
    # Соединение (Skip connection)
    out = add(x, y) -> relu
}
```

#### Обработка данных
Встроенные операторы для работы с датасетами без pandas/numpy:

```neuroflow
# Загрузка и нормализация
data = load_csv("data.csv")
data = normalize(data, method="minmax")
train_set, test_set = split(data, ratio=0.8)
```

### 4. Почему это проще Python?

| Задача | Python (PyTorch/Keras) | NeuroFlow |
| :--- | :--- | :--- |
| **Импорт** | `import torch`, `import nn`... | Не требуется |
| **Класс модели** | `class Net(nn.Module): ...` | `model Name { ... }` |
| **Forward pass** | `def forward(self, x): ...` | Поток описывается явно |
| **Цикл обучения** | `for epoch in range...`, `optimizer.zero_grad()`... | `train ... with ...` |
| **Проверка размеров** | Ошибка во время выполнения (Runtime Error) | Проверка при компиляции |

### 5. Как это могло бы работать "под капотом"

Чтобы этот язык стал реальностью, нужен **компилятор**.

1.  **Парсинг:** Код NeuroFlow читается и строится граф вычислений (Computational Graph).
2.  **Валидация:** Компилятор проверяет, что размеры тензоров совпадают (например, нельзя подать вектор 10x1 на слой, ожидающий 20x1). Это предотвращает 90% ошибок новичков.
3.  **Транспиляция:** Код переводится в оптимизированный C++ код или вызовы CUDA ядер (как в TensorFlow XLA), либо в Python-код для отладки.

### 6. Пример продвинутой функции: Transfer Learning

В NeuroFlow можно легко загружать предобученные веса:

```neuroflow
# Используем предобученную сверточную базу
base = load_model("imagenet_resnet.nf")
freeze(base) # Замораживаем веса базы

# Добавляем свою голову
x = base.output
new_head = dense(x, 5) -> softmax # 5 классов для моей задачи

model MyClassifier = connect(base, new_head)

train MyClassifier with (my_images, my_labels) only layers [new_head]
```

### 7. Заключение

**NeuroFlow** устраняет «шум» программного кода, оставляя только суть нейросети: **архитектуру** и **данные**.

*   **Для кого:** Для студентов, исследователей, инженеров, которые хотят быстро прототипировать идеи, не вникая в управление памятью и итераторы.
*   **Сложность реализации:** Высокая (нужно писать свой компилятор и бэкенд для GPU), но концептуально язык очень чистый.
