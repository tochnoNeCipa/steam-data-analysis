import os
import pandas as pd
import numpy as np

DATA_PATH = os.path.join("data", "steam_games.csv")
OUTLIER_THRESHOLD_FACTOR = 1.5

def run_pandas_analysis() -> None:
    print("\n" + "="*40 + "\nЧАСТЬ 2: PANDAS — НАЧАЛО АНАЛИЗА\n" + "="*40)
    
    # Загружаем датасет
    df = pd.read_csv(DATA_PATH, low_memory=False)
    
    print("\n--- ЗАДАНИЕ №5: ЗАГРУЗКА И ПЕРВИЧНЫЙ ОСМОТР ---")
    print(f"Форма DataFrame (строк, столбцов): {df.shape}")
    
    # Исправляем типы данных (переводим в числа, заменяя ошибки на NaN)
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
    df['Peak CCU'] = pd.to_numeric(df['Peak CCU'], errors='coerce')
    df['Positive'] = pd.to_numeric(df['Positive'], errors='coerce').fillna(0)
    df['Negative'] = pd.to_numeric(df['Negative'], errors='coerce').fillna(0)
    
    print("\nИнформация после корректировки типов:")
    print(df[['Name', 'Price', 'Peak CCU', 'Genres']].head(3))
    
    print("\n--- ЗАДАНИЕ №6: ОЧИСТКА ПРОПУСКОВ ---")
    print("Пропуски до очистки (топ-3 столбца):")
    print(df[['Price', 'Peak CCU', 'Genres']].isnull().sum())
    
    # Заполнение пропусков медианой/Unknown
    df['Name'] = df['Name'].fillna("Unknown Game")
    df['Genres'] = df['Genres'].fillna("Unknown Genre")
    df['Price'] = df['Price'].fillna(df['Price'].median())
    df['Peak CCU'] = df['Peak CCU'].fillna(df['Peak CCU'].median())
    
    print("\n--- ЗАДАНИЕ №7: ДУБЛИКАТЫ И ВЫБРОСЫ (IQR) ---")
    dup_count = df.duplicated(subset=['AppID']).sum()
    print(f"Найдено дубликатов по AppID: {dup_count}")
    if dup_count > 0:
        df = df.drop_duplicates(subset=['AppID'])
    
    # Считаем IQR по ЧЕСТНЫМ очищенным ценам
    q1_price = df['Price'].quantile(0.25)
    q3_price = df['Price'].quantile(0.75)
    iqr_price = q3_price - q1_price
    lower_bound = q1_price - OUTLIER_THRESHOLD_FACTOR * iqr_price
    upper_bound = q3_price + OUTLIER_THRESHOLD_FACTOR * iqr_price
    
    outliers_df = df[(df['Price'] < lower_bound) | (df['Price'] > upper_bound)]
    print(f"Границы для Price по IQR: [{lower_bound:.2f}, {upper_bound:.2f}]")
    print(f"Количество выбросов по цене: {outliers_df.shape[0]}")
    
    print("\n--- ЗАДАНИЕ №8: НОВЫЕ ПРИЗНАКИ ---")
    df['Total_Reviews'] = df['Positive'] + df['Negative']
    df['Price_Deviation'] = df['Price'] - df['Price'].mean()
    df['Main_Genre'] = df['Genres'].apply(lambda x: str(x).split(',')[0].strip())
    print("Столбцы Total_Reviews, Price_Deviation, Main_Genre успешно созданы.")
    
    print("\n--- ЗАДАНИЕ №9: ГРУППИРОВКА И СВОДНЫЕ ТАБЛИЦЫ ---")
    genre_stats = df.groupby('Main_Genre').agg(
        In_Market_Count=('AppID', 'count'),
        Average_Price=('Price', 'mean'),
        Max_Peak_CCU=('Peak CCU', 'max')
    ).sort_values(by='In_Market_Count', ascending=False)
    
    print("\nТоп-5 популярных жанров в Steam и их метрики:")
    print(genre_stats.head(5))
    
    print("\n--- ЗАДАНИЕ №10: СОРТИРОВКА И КВЕРИ (.query) ---")
    filtered_games = df.query("Price > 0 and `Peak CCU` > 100")
    print(f"Найдено платных активных игр через .query(): {filtered_games.shape[0]}")

if __name__ == "__main__":
    run_pandas_analysis()