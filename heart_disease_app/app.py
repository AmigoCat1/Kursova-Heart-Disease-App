"""Консольний застосунок до курсової роботи."""
from pathlib import Path
import json
import math

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# Назва, підказка, допустимі категорії (або None для кількісної ознаки)
FIELDS = [
    ('age', 'Вік, повних років', None),
    ('sex', 'Стать: 0 — жіноча, 1 — чоловіча', [0, 1]),
    ('cp', 'Тип болю: 1 — типова стенокардія, 2 — атипова, 3 — неангінальний біль, 4 — безсимптомний', [1, 2, 3, 4]),
    ('trestbps', 'Тиск у спокої, мм рт. ст.', None),
    ('chol', 'Холестерин, мг/дл', None),
    ('fbs', 'Цукор натще > 120 мг/дл: 0 — ні, 1 — так', [0, 1]),
    ('restecg', 'ЕКГ у спокої: 0 — норма, 1 — зміни ST-T, 2 — ознаки гіпертрофії лівого шлуночка', [0, 1, 2]),
    ('thalach', 'Максимальна ЧСС, уд/хв', None),
    ('exang', 'Стенокардія при навантаженні: 0 — ні, 1 — так', [0, 1]),
    ('oldpeak', 'Депресія сегмента ST (oldpeak)', None),
    ('slope', 'Нахил ST: 1 — висхідний, 2 — горизонтальний, 3 — низхідний', [1, 2, 3]),
    ('ca', 'Кількість великих судин, візуалізованих флюороскопією: 0–3', [0, 1, 2, 3]),
    ('thal', 'thal: 3 — норма, 6 — фіксований дефект, 7 — оборотний дефект', [3, 6, 7]),
]


def read_value(name, prompt, categories):
    while True:
        text = input(f'{prompt}: ').strip().replace(',', '.')
        try:
            value = float(text)
        except ValueError:
            print('Введіть число. Поле не може бути порожнім.')
            continue
        if not math.isfinite(value):
            print('Потрібне скінченне число.')
            continue
        if categories is not None and value not in categories:
            print('Допустимі значення:', categories)
            continue
        if categories is None:
            if name == 'oldpeak' and value < 0:
                print('Для цього застосунку oldpeak має бути не менше нуля.')
                continue
            if name != 'oldpeak' and value <= 0:
                print('Значення має бути більше нуля.')
                continue
            if name == 'age' and (not value.is_integer() or value > 120):
                print('Введіть цілий вік від 1 до 120 років.')
                continue
        return value


def main():
    model_path = BASE_DIR / 'heart_model.joblib'
    if not model_path.exists():
        print('Не знайдено heart_model.joblib поруч із app.py.')
        return
    model = joblib.load(model_path)
    metadata = json.loads((BASE_DIR / 'metadata.json').read_text(encoding='utf-8'))
    print('Класифікація Heart Disease — навчальний застосунок')
    print('Модель:', metadata['model_name'])
    print('Результат не є медичним діагнозом. Використовуйте дані навчальних прикладів.\n')
    while True:
        print('1 — Ввести ознаки')
        print('2 — Завантажити демонстраційний приклад')
        print('0 — Вийти')
        choice = input('Ваш вибір: ').strip()
        if choice == '0':
            break
        if choice == '1':
            values = {name: read_value(name, prompt, categories)
                      for name, prompt, categories in FIELDS}
        elif choice == '2':
            values = json.loads((BASE_DIR / 'example.json').read_text(encoding='utf-8'))
        else:
            print('Оберіть 0, 1 або 2.\n')
            continue
        sample = pd.DataFrame([values], columns=metadata['feature_names'])
        print('\nВхідні ознаки:')
        print(sample.to_string(index=False))
        prediction = int(model.predict(sample)[0])
        positive_index = list(model.classes_).index(1)
        probability = model.predict_proba(sample)[0, positive_index]
        print('\nПрогнозований клас:', prediction)
        print('За моделлю:', metadata['target_classes'][str(prediction)])
        print(f'Оцінка моделі для класу 1: {probability:.1%}')
        print('Це оцінка класифікатора, а не перевірена клінічна ймовірність.\n')


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\nРоботу завершено.')
