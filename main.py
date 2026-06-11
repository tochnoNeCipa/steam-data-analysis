from analysis.numpy_part import (
    load_steam_numeric_data,
    run_task_1,
    run_task_2,
    run_task_3,
    run_task_4
)
from analysis.pandas_part import run_pandas_analysis
from analysis.visualization_part import run_visualization

def main():
    print("=== ЗАПУСК КОМПЛЕКСНОГО АНАЛИЗА ДАННЫХ STEAM ===")
    
    # --- Часть 1: NumPy ---
    ccu_arr, price_arr, ratio_arr = load_steam_numeric_data("data/steam_games.csv")
    run_task_1(price_arr)
    run_task_2(price_arr, "Price")
    run_task_3(price_arr, "Price")
    run_task_4(price_arr, ratio_arr)
    
    # --- Часть 2: Pandas ---
    run_pandas_analysis()
    
    # --- Часть 3: Визуализация ---
    run_visualization()

if __name__ == "__main__":
    main()