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

    # измеренная зависимость для метода со сдвигом
    plt.plot(df['separability_ratio'], df['iterations'], marker='o', color='b',
             linewidth=2, markersize=8, label='метод со сдвигом (измерение)')

    # теоретическая оценка числа итераций: k ~ ln(eps) / ln(q)
    eps_target = 1e-12
    q_min = df['separability_ratio'].min()
    q_max = df['separability_ratio'].max()
    q_grid = np.linspace(q_min, q_max, 400)
    plt.plot(q_grid, np.log(eps_target) / np.log(q_grid), color='gray', linestyle='--',
             linewidth=1.5, label=r'оценка $k \approx \ln\varepsilon / \ln q$')

    # контрольная точка: обычный степенной метод (без сдвига) на тех же матрицах.
    # его скорость задаёт отношение двух старших СЧ, поэтому q не зависит от lambda_{n-1}
    if 'iterations_no_shift' in df.columns:
        ratio_ord = float(df['ratio_no_shift'].iloc[0])
        iters_ord = df['iterations_no_shift'].to_numpy(dtype=float)
        level = iters_ord.mean()
        plt.axhline(level, color='green', linestyle=':', linewidth=1.5,
                    label=rf'без сдвига: $q = \lambda_2/\lambda_1 = {ratio_ord:.2f}$')
        plt.plot(np.full(iters_ord.shape, ratio_ord), iters_ord, linestyle='none',
                 marker='D', color='green', markersize=7)
        plt.annotate(f'{level:.0f} итераций', xy=(ratio_ord, level),
                     xytext=(8, 10), textcoords='offset points', color='green')

    plt.xlabel(r'Отношение отделимости $q$')
    plt.ylabel('Число итераций до сходимости (лог. шкала)')
    plt.title('Влияние отделимости на скорость сходимости')
    plt.yscale('log')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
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

    # теоретическая граница из лекции: |d lambda| <= mu_p * ||dA||, для симметричной матрицы mu_p = 1
    pert = df['perturbation_norm'].to_numpy(dtype=float)
    err = df['eigenvalue_error'].to_numpy(dtype=float)
    lo, hi = pert.min(), pert.max()
    plt.loglog([lo, hi], [lo, hi], 'k--', linewidth=1.5,
               label=r'граница $|\delta\lambda| \le \|\delta A\|$ ($\mu_p = 1$)')

    # прямая с наклоном 1 через первую точку: показывает, что данные параллельны границе
    slope1 = err[0] / pert[0]
    plt.loglog([lo, hi], [slope1 * lo, slope1 * hi], color='gray', linestyle=':',
               linewidth=1.5, label=rf'наклон 1 (коэффициент ${slope1:.2f}$)')
    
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
    
    # теоретический закон (10): ошибка СВ ~ mu_p / зазор, то есть на лог-лог это наклон -1
    if len(cond_values) > 0:
        base = cond_values[0]  # кривая с наименьшим mu_p, то есть с наилучшей обусловленностью
        base_subset = df_conv[df_conv['skew_coefficient'] == base]
        const = np.median(base_subset['eigenvector_error'].to_numpy(dtype=float)
                          * base_subset['separability_gap'].to_numpy(dtype=float))
        gap_grid = np.array([df['separability_gap'].min(), df['separability_gap'].max()])
        plt.plot(gap_grid, const / gap_grid, color='black', linestyle='--', linewidth=1.5,
                 label=r'наклон $-1$: ошибка $\propto 1/$зазор')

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