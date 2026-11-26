import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['axes.titlesize'] = 14


def plot_separability():
    """Эксперимент 1: число итераций от отношения отделимости.

    По оси X — отношение соседних по модулю СЧ, логарифмическая шкала: только так
    на одном графике умещаются два разных отношения для одной и той же матрицы:
      * со сдвигом  q = |lambda_{n-1} - mu| / |lambda_n - mu|  (всегда < 1),
      * без сдвига  q = |lambda_{n-1}| / |lambda_n|            (это уже СЧ матрицы A).
    """
    df = pd.read_csv('./csv/separability_experiment.csv', sep=';')
    plt.figure(figsize=(9, 6))

    # 1) метод со сдвигом — то, что реально считает лабораторная
    plt.plot(df['separability_ratio'], df['iterations'], marker='o', color='b',
             linewidth=2, markersize=8,
             label=r'со сдвигом: $q = |\lambda_{n-1}-\mu|/|\lambda_n-\mu|$')

    # 2) та же пара СЧ, но без вычитания сдвига (отношение самих СЧ матрицы A)
    if 'ratio_natural' in df.columns:
        plt.plot(df['ratio_natural'], df['iterations'], marker='^', color='tab:orange',
                 linestyle='--', linewidth=2, markersize=8,
                 label=r'без сдвига: $q = |\lambda_{n-1}|/|\lambda_n|$')

    # 3) теоретическая оценка k ~ ln(eps)/ln(q); применима только при q < 1
    eps_target = 1e-12
    q_min = float(df['separability_ratio'].min())
    q_max = float(df['separability_ratio'].max())
    q_grid = np.linspace(q_min, q_max, 400)
    plt.plot(q_grid, np.log(eps_target) / np.log(q_grid), color='gray', linestyle='--',
             linewidth=1.5, label=r'оценка $k \approx \ln\varepsilon/\ln q$')

    # 4) обычный степенной метод на тех же матрицах: его скорость задаёт lambda_2/lambda_1
    if 'iterations_no_shift' in df.columns:
        ratio_ord = float(df['ratio_no_shift'].iloc[0])
        iters_ord = df['iterations_no_shift'].to_numpy(dtype=float)
        plt.plot(np.full(iters_ord.shape, ratio_ord), iters_ord, linestyle='none',
                 marker='D', color='green', markersize=7,
                 label=rf'степенной метод: $q = \lambda_2/\lambda_1 = {ratio_ord:.2f}$')
        plt.annotate(f'{iters_ord.mean():.0f} итераций', xy=(ratio_ord, iters_ord.mean()),
                     xytext=(10, -20), textcoords='offset points', color='green')

    # граница q = 1: слева отношения «работают» как скорость сходимости, справа — нет
    plt.axvline(1.0, color='black', linestyle=':', linewidth=1.2, alpha=0.7)

    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel(r'Отношение отделимости $q$ (лог. шкала)')
    plt.ylabel('Число итераций до сходимости (лог. шкала)')
    plt.title('Влияние отделимости на скорость сходимости')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend(loc='upper left')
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

    # теоретическая кривая Y = X: |d lambda| = ||dA|| при mu_p = 1
    pert = df['perturbation_norm'].to_numpy(dtype=float)
    err = df['eigenvalue_error'].to_numpy(dtype=float)
    lo, hi = pert.min(), pert.max()
    plt.loglog([lo, hi], [lo, hi], 'k--', linewidth=2.0,
               label=r'теория $Y = X$: $|\delta\lambda| = \|\delta A\|$ ($\mu_p = 1$)')

    # наклон 1 через первую точку: показывает, что данные параллельны Y = X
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


def plot_skew_fixed_gap():
    """Эксперимент 4.1: зазор отделимости фиксирован, меняется коэффициент перекоса."""
    df = pd.read_csv('./csv/skew_separability_experiment.csv', sep=';')
    df_conv = df[df['converged'] == 1]
    df_div = df[df['converged'] == 0]

    plt.figure(figsize=(9, 6))

    gaps = sorted(df_conv['separability_gap'].unique(), reverse=True)
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']

    # одна кривая на каждое фиксированное значение зазора
    for i, gap in enumerate(gaps):
        subset = df_conv[df_conv['separability_gap'] == gap].sort_values('skew_coefficient')
        plt.plot(subset['skew_coefficient'], subset['eigenvector_error'],
                 marker='o', color=colors[i % len(colors)], linewidth=2, markersize=8,
                 label=rf'зазор $|\lambda_n-\lambda_{{n-1}}| = {gap:g}$')

    if not df_div.empty:
        plt.scatter(df_div['skew_coefficient'], df_div['eigenvector_error'],
                    marker='x', color='black', s=150, linewidths=2,
                    label='нет сходимости', zorder=5)

    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel(r'Коэффициент перекоса $\mu_p$ (лог. шкала)')
    plt.ylabel(r'Ошибка собственного вектора $\|\Delta x\|$')
    plt.title(r'4.1: зазор фиксирован, меняется перекос $\mu_p$')
    plt.legend(title='отделимость', fontsize=10, title_fontsize=10)
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('./png/plot_4a_skew.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_separability_fixed_skew():
    """Эксперимент 4.2: коэффициент перекоса фиксирован, меняется зазор."""
    df = pd.read_csv('./csv/skew_separability_experiment.csv', sep=';')
    df_conv = df[df['converged'] == 1]
    df_div = df[df['converged'] == 0]

    plt.figure(figsize=(9, 6))

    cond_values = sorted(df_conv['skew_coefficient'].unique())
    colors = ['green', 'blue', 'orange', 'red']

    # одна кривая на каждое фиксированное значение перекоса
    for i, cond in enumerate(cond_values):
        subset = df_conv[df_conv['skew_coefficient'] == cond].sort_values('separability_gap')
        mu_p_val = subset['skew_coefficient'].iloc[0]
        plt.plot(subset['separability_gap'], subset['eigenvector_error'],
                 marker='o', color=colors[i % len(colors)], linewidth=2, markersize=8,
                 label=rf'$\mu_p \approx {mu_p_val:.1f}$')

    # теоретический закон (10): ошибка СВ ~ mu_p / зазор, на лог-лог это наклон -1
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

    plt.xlabel(r'Зазор отделимости $|\lambda_n - \lambda_{n-1}|$ (лог. шкала)')
    plt.ylabel(r'Ошибка собственного вектора $\|\Delta x\|$')
    plt.title(r'4.2: перекос фиксирован, меняется зазор отделимости')
    plt.xscale('log')
    plt.yscale('log')
    plt.legend(title='Коэфф. перекоса')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('./png/plot_4b_separability.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    print("Построение графиков...")
    plot_separability()
    plot_accuracy()
    plot_stability()
    plot_skew_fixed_gap()
    plot_separability_fixed_skew()
    print("Графики успешно сохранены в папку ./png/")
