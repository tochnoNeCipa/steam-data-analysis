import os
import numpy as np
import csv

# --- КОНСТАНТЫ ---
DATA_PATH = os.path.join("data", "steam_games.csv")

# Индексы колонок в CSV: Peak CCU (4), Price (6), Positive (22), Negative (23)
COL_PEAK_CCU = 4
COL_PRICE = 6
COL_POSITIVE = 22
COL_NEGATIVE = 23

WINDOW_SIZE = 7  # Размер окна для скользящего среднего

def load_steam_numeric_data(file_path: str) -> tuple:
    """
    Загружает числовые столбцы из CSV-файла без использования Pandas, 
    корректно обрабатывая сложные текстовые блоки через встроенный модуль csv.
    
    :param file_path: Путь к файлу steam_games.csv
    :return: Кортеж из трех одномерных NumPy массивов (float64)
    """
    peak_ccu_list = []
    price_list = []
    pos_ratio_list = []
    
    with open(file_path, "r", encoding="utf-8") as f:
        # csv.reader автоматически учитывает кавычки и экранирование
        reader = csv.reader(f)
        # Пропускаем заголовок
        next(reader)
        
        for row in reader:
            try:
                # Извлекаем нужные ячейки по индексам констант
                peak_ccu = float(row[COL_PEAK_CCU]) if row[COL_PEAK_CCU] else 0.0
                price = float(row[COL_PRICE]) if row[COL_PRICE] else 0.0
                pos = float(row[COL_POSITIVE]) if row[COL_POSITIVE] else 0.0
                neg = float(row[COL_NEGATIVE]) if row[COL_NEGATIVE] else 0.0
                
                # Расчет процента положительных отзывов
                total_reviews = pos + neg
                ratio = (pos / total_reviews * 100) if total_reviews > 0 else np.nan
                
                peak_ccu_list.append(peak_ccu)
                price_list.append(price)
                pos_ratio_list.append(ratio)
                
            except (ValueError, IndexError):
                # Если в строке повредились данные, просто идем дальше
                continue

    # Превращаем в полноценные заполненные NumPy массивы
    return (np.array(peak_ccu_list, dtype=np.float64), 
            np.array(price_list, dtype=np.float64), 
            np.array(pos_ratio_list, dtype=np.float64))

def run_task_1(price_arr: np.ndarray) -> None:
    """
    Задание №1: Создание и изучение массивов.
    """
    print("\n--- ЗАДАНИЕ №1: ИЗУЧЕНИЕ МАССИВОВ (Столбец Price) ---")
    print(f"Форма массива (.shape): {price_arr.shape}")
    print(f"Тип данных (.dtype):   {price_arr.dtype}")
    print(f"Число элементов (.size): {price_arr.size}")
    
    # Срезы
    print(f"Первые 10 элементов: {price_arr[:10]}")
    print(f"Каждый третий элемент из первых 15: {price_arr[:15:3]}")
    
    # Решейп (изменим форму во временную матрицу, если элементов хватает)
    if price_arr.size >= 6:
        reshaped = price_arr[:6].reshape(2, 3)
        print(f"Пример .reshape(2, 3):\n{reshaped}")

def run_task_2(arr: np.ndarray, name: str) -> None:
    """
    Задание №2: Описательная статистика вручную.
    """
    print(f"\n--- ЗАДАНИЕ №2: СТАТИСТИКА ДЛЯ СТОЛБЦА {name} ---")
    # Игнорируем NaN при расчетах, так как в данных могут быть пропуски
    print(f"Минимум: {np.nanmin(arr)}")
    print(f"Максимум: {np.nanmax(arr)}")
    print(f"Среднее значение: {np.nanmean(arr):.2f}")
    print(f"Медиана: {np.nanmedian(arr):.2f}")
    print(f"Стандартное отклонение (std): {np.nanstd(arr):.2f}")
    print(f"Дисперсия (var): {np.nanvar(arr):.2f}")
    
    # Перцентили
    p25 = np.nanpercentile(arr, 25)
    p50 = np.nanpercentile(arr, 50)
    p75 = np.nanpercentile(arr, 75)
    print(f"Перцентили: 25-й = {p25:.2f}, 50-й = {p50:.2f}, 75-й = {p75:.2f}")
    
    # Индексы экстримумов
    print(f"Индекс минимального: {np.nanargmin(arr)}")
    print(f"Индекс максимального: {np.nanargmax(arr)}")

def run_task_3(arr: np.ndarray, name: str) -> None:
    """
    Задание №3: Фильтрация и булева индексация.
    """
    print(f"\n--- ЗАДАНИЕ №3: ФИЛЬТРАЦИЯ И ВЫБРОСЫ ({name}) ---")
    mean_val = np.nanmean(arr)
    std_val = np.nanstd(arr)
    
    # Фильтрация значений выше среднего
    above_mean = arr[arr > mean_val]
    print(f"Элементов выше среднего: {above_mean.size} из {arr.size}")
    
    # Поиск выбросов по правилу 2-х сигм (mean +- 2*std)
    outliers = arr[(arr < (mean_val - 2 * std_val)) | (arr > (mean_val + 2 * std_val))]
    print(f"Количество выбросов (вне mean ± 2*std): {outliers.size}")
    
    # Использование np.where для разметки
    labels = np.where(arr > mean_val, "высокий", "низкий")
    print(f"Пример разметки через np.where (первые 5): {labels[:5]}")
    
    # Подсчет пропущенных (NaN)
    nan_count = np.sum(np.isnan(arr))
    print(f"Количество пропущенных значений: {nan_count} ({nan_count/arr.size*100:.2f}%)")

def run_task_4(price_arr: np.ndarray, ratio_arr: np.ndarray) -> None:
    """
    Задание №4: Математические операции и векторизация.
    """
    print("\n--- ЗАДАНИЕ №4: МАТЕМАТИЧЕСКИЕ ОПЕРАЦИИ ---")
    
    # Очистим данные от NaN для корректных математических трансформаций
    mask = ~np.isnan(price_arr) & ~np.isnan(ratio_arr)
    p_clean = price_arr[mask]
    r_clean = ratio_arr[mask]
    
    if p_clean.size == 0:
        print("Недостаточно данных для мат. операций.")
        return

    # Min-Max нормализация цены -> [0, 1]
    p_min, p_max = p_clean.min(), p_clean.max()
    min_max_scaled = (p_clean - p_min) / (p_max - p_min) if p_max != p_min else p_clean
    print(f"Min-Max нормализация цены (первые 3): {min_max_scaled[:3]}")
    
    # Z-нормализация цены
    z_scaled = (p_clean - p_clean.mean()) / p_clean.std() if p_clean.std() != 0 else p_clean
    print(f"Z-нормализация цены (первые 3): {z_scaled[:3]}")
    
    # Скользящее среднее через np.convolve
    # Используем режим 'valid', чтобы не было краевых эффектов
    moving_avg = np.convolve(p_clean, np.ones(WINDOW_SIZE)/WINDOW_SIZE, mode='valid')
    print(f"Первые 3 значения скользящего среднего (окно={WINDOW_SIZE}): {moving_avg[:3]}")
    
    # Попарная корреляция между Price и Positive_Ratio
    corr_matrix = np.corrcoef(p_clean, r_clean)
    print(f"Матрица корреляции между Price и Positive_Ratio:\n{corr_matrix}")
    print(f"Коэффициент корреляции r = {corr_matrix[0, 1]:.4f}")