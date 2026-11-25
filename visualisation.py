import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['axes.titlesize'] = 14

def plot_separability():
    df = pd.read_csv('./csv/separability_experiment.csv', sep=';')
    plt.figure(figsize=(8, 6))
    plt.plot(df['separability_ratio'], df['iterations'], marker='o', color='b', linewidth=2, markersize=8)
    plt.xlabel(r'Отношение отделимости $q = |\lambda_{n-1} - \mu| / |\lambda_n - \mu|$')
    plt.ylabel('Число итераций до сходимости')
    plt.title('Влияние отделимости на скорость сходимости (метод со сдвигом)')
    plt.xticks(df['separability_ratio'], rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('./png/plot_1_separability.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_accuracy():
    df = pd.read_csv('./csv/accuracy_experiment.csv', sep=';')
    
    # ФИКС: заменяем точные нули на машинный эпсилон, чтобы log не уходил в -inf
    eps_machine = 1e-16
    df['actual_error'] = df['actual_error'].replace(0, eps_machine)
    df['actual_error_vec'] = df['actual_error_vec'].replace(0, eps_machine)
    
    plt.figure(figsize=(8, 6))
    plt.loglog(df['target_epsilon'], df['actual_error'], marker='s', color='g', linewidth=2, markersize=8, label=r'Ошибка СЧ ($\Delta\lambda$)')
    plt.loglog(df['target_epsilon'], df['actual_error_vec'], marker='^', color='b', linewidth=2, markersize=8, label=r'Ошибка СВ ($\Delta x$)')
    
    min_eps = df['target_epsilon'].min()
    max_eps = df['target_epsilon'].max()
    plt.loglog([min_eps, max_eps], [min_eps, max_eps], 'k--', linewidth=1.5, label=r'Идеальная оценка ($y=x$)')
    
    plt.xlabel(r'Заданная точность $\epsilon$')
    plt.ylabel('Фактическая ошибка')
    plt.title('Достижение требуемой точности по СЧ и СВ')
    plt.legend()
    plt.grid(True, which="both", linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('./png/plot_2_accuracy.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_stability():
    df = pd.read_csv('./csv/stability_experiment.csv', sep=';')
    plt.figure(figsize=(8, 6))
    plt.loglog(df['perturbation_norm'], df['eigenvalue_error'], marker='o', color='r', linewidth=2, markersize=8, label=r'Ошибка $\Delta\lambda$')
    plt.loglog(df['perturbation_norm'], df['eigenvector_error'], marker='s', color='b', linewidth=2, markersize=8, label=r'Ошибка $\Delta x$')
    
    plt.xlabel(r'Норма возмущения $\|\delta A\|$')
    plt.ylabel('Ошибка')
    plt.title(r'Устойчивость АПСЗ при возмущении (симметричная матрица, $\mu_p = 1$)')
    plt.legend()
    plt.grid(True, which="both", linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('./png/plot_3_stability.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_skew_separability():
    df = pd.read_csv('./csv/skew_separability_experiment.csv', sep=';')
    
    # РАЗДЕЛЯЕМ ДАННЫЕ: сошедшиеся и не сошедшиеся
    df_conv = df[df['converged'] == 1]
    df_div = df[df['converged'] == 0]
    
    plt.figure(figsize=(9, 6))
    
    cond_values = sorted(df_conv['skew_coefficient'].unique())
    colors = ['green', 'blue', 'orange', 'red']
    
    # Рисуем линии только для сошедшихся точек
    for i, cond in enumerate(cond_values):
        subset = df_conv[df_conv['skew_coefficient'] == cond].sort_values('separability_gap')
        mu_p_val = subset['skew_coefficient'].iloc[0]
        plt.plot(subset['separability_gap'], subset['eigenvector_error'], 
                 marker='o', color=colors[i % len(colors)], linewidth=2, markersize=8,
                 label=rf'$\mu_p \approx {mu_p_val:.1f}$')
    
    # ОТМЕЧАЕМ ТОЧКИ НЕДОСХОДИМОСТИ КРЕСТИКАМИ
    if not df_div.empty:
        plt.scatter(df_div['separability_gap'], df_div['eigenvector_error'], 
                    marker='x', color='black', s=150, linewidths=2, 
                    label='Недосходимость (converged=no)', zorder=5)
    
    plt.xlabel(r'Зазор отделимости $|\lambda_n - \lambda_{n-1}|$')
    plt.ylabel(r'Ошибка собственного вектора $\|\Delta x\|$')
    plt.title('Влияние коэффициента перекоса и отделимости на устойчивость')
    plt.xscale('log')
    plt.yscale('log')
    plt.legend(title='Коэфф. перекоса')
    plt.grid(True, which="both", linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('./png/plot_4_skew_separability.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    print("Построение графиков...")
    plot_separability()
    plot_accuracy()
    plot_stability()
    plot_skew_separability()
    print("Графики успешно сохранены в папку ./png/")