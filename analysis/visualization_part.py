import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- КОНСТАНТЫ ---
DATA_PATH = os.path.join("data", "steam_games.csv")
OUTPUT_DIR = "output"

# Создаем папку для графиков, если её ещё нет
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def run_visualization() -> None:
    """
    Основная функция для выполнения Части 3.
    Генерирует и сохраняет 5 аналитических графиков на основе данных Steam.
    """
    print("\n" + "="*40 + "\nЧАСТЬ 3: ВИЗУАЛИЗАЦИЯ — СТАРТ ГЕНЕРАЦИИ ГРАФИКОВ\n" + "="*40)
    
    # Загружаем и предочищаем данные для корректных графиков
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce').fillna(df['Price'].median())
    df['Peak CCU'] = pd.to_numeric(df['Peak CCU'], errors='coerce').fillna(0)
    df['Positive'] = pd.to_numeric(df['Positive'], errors='coerce').fillna(0)
    df['Negative'] = pd.to_numeric(df['Negative'], errors='coerce').fillna(0)
    df['Total_Reviews'] = df['Positive'] + df['Negative']
    df['Main_Genre'] = df['Genres'].fillna("Unknown Genre").apply(lambda x: str(x).split(',')[0].strip())

    # Настройка общего стиля графиков
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # ==========================================
    # 1. Bar Chart: Сравнение средних цен по топ-5 жанрам
    # ==========================================
    plt.figure(figsize=(10, 6))
    top_genres = df['Main_Genre'].value_counts().head(5).index
    genre_prices = df[df['Main_Genre'].isin(top_genres)].groupby('Main_Genre')['Price'].mean().sort_values()
    
    bars = plt.bar(genre_prices.index, genre_prices.values, color='skyblue', edgecolor='black')
    plt.title('Сравнение средних цен по топ-5 популярным жанрам в Steam', fontsize=14, fontweight='bold')
    plt.xlabel('Главный жанр игры', fontsize=12)
    plt.ylabel('Средняя цена ($)', fontsize=12)
    
    # Добавляем значения на бары
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.3, f"${yval:.2f}", ha='center', va='bottom', fontsize=10)
        
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '1_bar_chart_prices.png'), dpi=300)
    plt.close()
    print("[1/5] Bar chart успешно сохранен.")

    # ==========================================
    # 2. Line Chart: Динамика изменения средней цены от онлайна (упорядоченный показатель)
    # ==========================================
    plt.figure(figsize=(10, 6))
    # Группируем игры по диапазонам онлайна и смотрим среднюю цену
    df['CCU_Group'] = pd.qcut(df['Peak CCU'].rank(method='first'), q=10, labels=[f"Q{i}" for i in range(1, 11)])
    ccu_line = df.groupby('CCU_Group',  observed=False)['Price'].mean()
    
    plt.plot(ccu_line.index, ccu_line.values, marker='o', color='darkorange', linewidth=2, label='Средняя цена')
    plt.title('Динамика изменения средней цены игры в зависимости от группы онлайна', fontsize=14, fontweight='bold')
    plt.xlabel('Группы популярности (от низкого CCU к высокому)', fontsize=12)
    plt.ylabel('Средняя цена ($)', fontsize=12)
    plt.legend()
    
    # Аннотация минимума/максимума
    plt.annotate('Пик стоимости у популярных игр', xy=('Q10', ccu_line['Q10']), xytext=('Q7', ccu_line['Q10'] - 2),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))
                 
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '2_line_chart_trends.png'), dpi=300)
    plt.close()
    print("[2/5] Line chart успешно сохранен.")

    # ==========================================
    # 3. Histogram: Распределение цен (срез до 50$ для наглядности)
    # ==========================================
    plt.figure(figsize=(10, 6))
    price_subset = df[df['Price'] <= 50]['Price']
    
    plt.hist(price_subset, bins=25, color='lightgreen', edgecolor='black', alpha=0.7)
    mean_p = price_subset.mean()
    median_p = price_subset.median()
    
    plt.axvline(mean_p, color='red', linestyle='--', linewidth=2, label=f'Среднее: ${mean_p:.2f}')
    plt.axvline(median_p, color='blue', linestyle='-', linewidth=2, label=f'Медиана: ${median_p:.2f}')
    
    plt.title('Распределение цен на игры в Steam (до $50)', fontsize=14, fontweight='bold')
    plt.xlabel('Цена ($)', fontsize=12)
    plt.ylabel('Количество игр', fontsize=12)
    plt.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '3_histogram_prices.png'), dpi=300)
    plt.close()
    print("[3/5] Histogram успешно сохранен.")

    # ==========================================
    # 4. Scatter Plot: Связь цены и количества отзывов
    # ==========================================
    plt.figure(figsize=(10, 6))
    # Берем подвыборку активных игр, чтобы точки не слиплись
    scatter_data = df[(df['Price'] <= 60) & (df['Total_Reviews'] > 100) & (df['Total_Reviews'] < 50000)]
    
    plt.scatter(scatter_data['Price'], scatter_data['Total_Reviews'], alpha=0.4, color='purple', edgecolors='none', s=15)
    
    # Линия тренда
    m, b = np.polyfit(scatter_data['Price'], scatter_data['Total_Reviews'], 1)
    plt.plot(scatter_data['Price'], m*scatter_data['Price'] + b, color='red', linewidth=2, label='Линия тренда')
    
    corr_coef = scatter_data['Price'].corr(scatter_data['Total_Reviews'])
    
    plt.title(f'Связь цены игры и количества отзывов (r = {corr_coef:.4f})', fontsize=14, fontweight='bold')
    plt.xlabel('Цена игры ($)', fontsize=12)
    plt.ylabel('Общее количество отзывов', fontsize=12)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '4_scatter_plot.png'), dpi=300)
    plt.close()
    print("[4/5] Scatter plot успешно сохранен.")

    # ==========================================
    # 5. Дополнительный график (Box Plot): Распределение цен по ТОП жанрам (выбросы)
    # ==========================================
    plt.figure(figsize=(11, 6))
    boxplot_data = [df[(df['Main_Genre'] == genre) & (df['Price'] <= 40)]['Price'] for genre in top_genres]
    
    plt.boxplot(boxplot_data, tick_labels=top_genres, patch_artist=True,
                boxprops=dict(facecolor='lavender', color='darkblue'),
                flierprops=dict(marker='o', markerfacecolor='red', markersize=4, alpha=0.5))
                
    plt.title('Ящик с усами (Box Plot) цен для ключевых жанров Steam', fontsize=14, fontweight='bold')
    plt.xlabel('Жанр', fontsize=12)
    plt.ylabel('Цена ($)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '5_box_plot_outliers.png'), dpi=300)
    plt.close()
    print("[5/5] Дополнительный Box plot успешно сохранен.")
    print("\n" + "="*40 + "\nВСЕ ГРАФИКИ СГЕНЕРИРОВАНЫ И СОХРАНЕНЫ В ПАПКУ output/\n" + "="*40)

if __name__ == "__main__":
    run_visualization()