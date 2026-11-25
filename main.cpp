#include "matrix_class.h"
#include <fstream>
#include <random>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <locale>

// --- константы ---
inline constexpr size_t MATRIX_SIZE = 10; // размерность матрицы N
inline constexpr double DEFAULT_EPSILON = 1e-12; // точность по умолчанию
inline constexpr size_t MAX_ITERATIONS = 1000000; // максимальное число итераций
inline constexpr double PERTURBATION_NORM = 1e-4; // норма возмущения для исследования устойчивости

// --- enum class для типов экспериментов ---
enum class ExperimentType {
    Separability, // влияние отделимости на сходимость
    Accuracy, // проверка точности от заданной epsilon
    Stability, // устойчивость при возмущении матрицы
    SkewAndSeparability // влияние коэффициента перекоса и отделимости на устойчивость
};

// --- структуры для результатов экспериментов ---

/**
 * @brief результат эксперимента по влиянию отделимости
 * @details хранит отношение отделимости для метода со сдвигом и число итераций до сходимости
 */
struct SeparabilityResult {
    double separability_ratio; // отношение |lambda_{n-1} - mu| / |lambda_n - mu|
    size_t iterations; // число итераций до сходимости
    double eigenvalue; // найденное минимальное собственное число
    double residual; // достигнутая невязка
};

/**
 * @brief результат эксперимента по проверке точности
 * @details хранит заданную epsilon и фактическую ошибку
 */
struct AccuracyResult {
    double target_epsilon; // заданная точность epsilon
    double actual_error; // фактическая ошибка |lambda_found - lambda_exact|
    double actual_error_vec; // ошибка СВ
    size_t iterations; // число итераций
    double residual; // достигнутая невязка
};

/**
 * @brief результат эксперимента по устойчивости
 * @details хранит норму возмущения и ошибки в собственном числе и векторе
 */
struct StabilityResult {
    double perturbation_norm; // норма возмущения ||delta A||
    double eigenvalue_error; // ошибка |lambda_perturbed - lambda_exact|
    double eigenvector_error; // ошибка ||x_perturbed - x_exact||
    double skew_coefficient; // коэффициент перекоса mu_p
    double separability_gap; // зазор |lambda_n - lambda_{n-1}|
    bool converged; // флаг сошлось или нет
};

/**
 * @brief результат степенного метода
 * @details хранит найденное собственное число, вектор и статистику
 */
struct EigenSolverResult {
    double eigenvalue; // найденное собственное число
    std::vector<double> eigenvector; // найденный собственный вектор
    size_t iterations; // число итераций
    double residual; // достигнутая невязка
    bool converged; // флаг сходимости
};

// --- генераторы матриц ---

/**
 * @brief генерация случайной ортогональной матрицы через QR-разложение
 * @param n размерность матрицы
 * @param seed seed для генератора случайных чисел
 * @return ортогональная матрица Q размером N x N
 * @details генерирует случайную матрицу M, вычисляет QR-разложение методом Гивенса, возвращает Q
 */
Matrix<double> GenerateOrthogonalMatrix(size_t n, unsigned int seed = 42) {
    std::mt19937 gen(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    
    // генерируем случайную матрицу M
    Matrix<double> m(n, n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            m(i, j) = dist(gen);
        }
    }
    
    // QR-разложение методом Гивенса
    // накапливаем произведение вращений в матрице Q
    Matrix<double> q(n, n);
    for (size_t i = 0; i < n; ++i) {
        q(i, i) = 1.0; // единичная матрица
    }
    
    Matrix<double> r(m); // копия исходной матрицы
    
    for (size_t k = 0; k < n - 1; ++k) {
        for (size_t i = k + 1; i < n; ++i) {
            if (std::abs(r(k, k)) < 1e-15 && std::abs(r(i, k)) < 1e-15) {
                continue;
            }
            double r_norm = std::hypot(r(k, k), r(i, k));
            double c = r(k, k) / r_norm;
            double s = r(i, k) / r_norm;
            
            // применяем вращение к R
            for (size_t j = k; j < n; ++j) {
                double temp_k = c * r(k, j) + s * r(i, j);
                double temp_i = -s * r(k, j) + c * r(i, j);
                r(k, j) = temp_k;
                r(i, j) = temp_i;
            }
            
            // накапливаем вращение в Q
            for (size_t j = 0; j < n; ++j) {
                double temp_k = c * q(k, j) + s * q(i, j);
                double temp_i = -s * q(k, j) + c * q(i, j);
                q(k, j) = temp_k;
                q(i, j) = temp_i;
            }
        }
    }
    
    // транспонируем Q, так как мы накапливали Q^T
    return q.Transpose();
}

/**
 * @brief генерация диагональной матрицы Lambda с заданными собственными числами
 * @param eigenvalues вектор собственных чисел (отсортирован по убыванию)
 * @return диагональная матрица Lambda
 */
Matrix<double> GenerateDiagonalMatrix(const std::vector<double>& eigenvalues) {
    size_t n = eigenvalues.size();
    Matrix<double> lambda(n, n);
    for (size_t i = 0; i < n; ++i) {
        lambda(i, i) = eigenvalues[i];
    }
    return lambda;
}

/**
 * @brief генерация симметричной матрицы A = Q * Lambda * Q^T
 * @param q ортогональная матрица
 * @param lambda диагональная матрица собственных чисел
 * @return симметричная матрица A
 */
Matrix<double> GenerateSymmetricMatrix(const Matrix<double>& q, const Matrix<double>& lambda) {
    // A = Q * Lambda * Q^T
    Matrix<double> q_t = q.Transpose();
    Matrix<double> temp = q * lambda;
    return temp * q_t;
}

/**
 * @brief генерация несимметричной матрицы A = S * Lambda * S^{-1} с контролируемым числом обусловленности
 * @param q1 первая ортогональная матрица
 * @param q2 вторая ортогональная матрица (отличная от q1)
 * @param lambda диагональная матрица собственных чисел
 * @param condition_number желаемое число обусловленности матрицы S
 * @return несимметричная матрица A
 * @details формирует S = Q1 * D * Q2, где D - диагональная матрица с возрастающими элементами.
 *          использование двух разных ортогональных матриц гарантирует неортогональность S
 *          и рост коэффициента перекоса mu_p вместе с cond(S)
 */
Matrix<double> GenerateNonSymmetricMatrix(const Matrix<double>& q1, const Matrix<double>& q2, 
                                          const Matrix<double>& lambda, double condition_number) {
    size_t n = q1.GetRows();
    
    // создаем диагональную матрицу D с элементами от 1 до condition_number
    Matrix<double> d(n, n);
    for (size_t i = 0; i < n; ++i) {
        d(i, i) = 1.0 + static_cast<double>(i) * (condition_number - 1.0) / static_cast<double>(n - 1);
    }
    
    // S = Q1 * D * Q2
    Matrix<double> temp = q1 * d;
    Matrix<double> s = temp * q2;
    
    // A = S * Lambda * S^{-1}
    Matrix<double> s_inv = s.Inverse();
    Matrix<double> temp2 = s * lambda;
    return temp2 * s_inv;
}

/**
 * @brief вычисление коэффициента перекоса mu_p для p-го собственного числа
 * @param s матрица правых собственных векторов (столбцы S)
 * @param p индекс собственного числа (от 0 до N-1)
 * @return коэффициент перекоса mu_p
 * @details mu_p = ||w_p|| * ||u_p|| / |(w_p, u_p)|, где w_p - p-й столбец S,
 *          u_p - p-й столбец (S^{-1})^T
 */
double ComputeSkewCoefficient(const Matrix<double>& s, size_t p) {
    size_t n = s.GetRows();
    
    // w_p - p-й столбец S
    std::vector<double> w_p(n);
    for (size_t i = 0; i < n; ++i) {
        w_p[i] = s(i, p);
    }
    
    // S_inv = S^{-1}
    Matrix<double> s_inv = s.Inverse();
    
    // u_p - p-й столбец (S^{-1})^T = p-я строка S^{-1}
    std::vector<double> u_p(n);
    for (size_t i = 0; i < n; ++i) {
        u_p[i] = s_inv(p, i);
    }
    
    // mu_p = ||w_p|| * ||u_p|| / |(w_p, u_p)|
    double w_norm = VecNorm2(w_p);
    double u_norm = VecNorm2(u_p);
    double dot_product = std::abs(VecDotProduct(w_p, u_p));
    
    if (dot_product < 1e-15) {
        return 1e15; // защита от деления на ноль
    }
    
    return (w_norm * u_norm) / dot_product;
}

// --- солверы степенного метода ---

/**
 * @brief степенной метод с нормировкой для поиска максимального по модулю собственного числа
 * @param a матрица A
 * @param epsilon точность остановки
 * @param max_iter максимальное число итераций
 * @return результат степенного метода
 * @details использует нормировку по бесконечной норме с сохранением знака mu_k (формула 45 из лекции)
 */
EigenSolverResult PowerMethodMax(const Matrix<double>& a, double epsilon = DEFAULT_EPSILON, size_t max_iter = MAX_ITERATIONS) {
    size_t n = a.GetRows();
    EigenSolverResult result;
    result.converged = false;
    
    // начальный вектор - единичный
    std::vector<double> y(n, 1.0);
    double lambda = 0.0; // будет храниться mu_k
    
    for (size_t iter = 0; iter < max_iter; ++iter) {
        // y_new = A * y
        std::vector<double> y_new = a * y;
        
        // находим элемент с максимальным модулем и сохраняем его знак (формула 45)
        size_t max_idx = 0;
        for (size_t i = 1; i < n; ++i) {
            if (std::abs(y_new[i]) > std::abs(y_new[max_idx])) {
                max_idx = i;
            }
        }
        double mu = y_new[max_idx]; // сохраняем знак!
        
        if (std::abs(mu) < 1e-15) {
            break; // матрица вырождена
        }
        
        // нормировка вектора
        for (size_t i = 0; i < n; ++i) {
            y_new[i] /= mu;
        }
        
        // mu_k -> lambda_1 (формула 50 из лекции)
        lambda = mu;
        
        // вычисляем невязку ||A*y - lambda*y||_2 / ||y||_2 (формула 89)
        std::vector<double> a_y = a * y_new;
        std::vector<double> residual_vec = a_y - lambda * y_new;
        double residual = VecNorm2(residual_vec) / VecNorm2(y_new);
        
        // проверка сходимости
        if (residual < epsilon) {
            result.eigenvalue = lambda;
            result.eigenvector = y_new;
            result.iterations = iter + 1;
            result.residual = residual;
            result.converged = true;
            return result;
        }
        
        y = y_new;
    }
    
    // если не сошелся за max_iter итераций
    std::vector<double> a_y = a * y;
    std::vector<double> residual_vec = a_y - lambda * y;
    double residual = VecNorm2(residual_vec) / VecNorm2(y);
    
    result.eigenvalue = lambda;
    result.eigenvector = y;
    result.iterations = max_iter;
    result.residual = residual;
    result.converged = false;
    
    return result;
}

/**
 * @brief степенной метод со сдвигом для поиска минимального по модулю собственного числа
 * @param a матрица A
 * @param epsilon точность остановки
 * @param max_iter максимальное число итераций
 * @return результат степенного метода
 * @details строит матрицу B = A - mu * E, где mu = ||A||_inf, применяет степенной метод к B,
 *          затем восстанавливает собственное число A: lambda_A = lambda_B + mu
 */
EigenSolverResult PowerMethodMinWithShift(const Matrix<double>& a, double epsilon = DEFAULT_EPSILON, size_t max_iter = MAX_ITERATIONS) {
    size_t n = a.GetRows();
    
    // сдвиг mu = ||A||_inf (гарантирует mu > lambda_1 для положительно определённой матрицы)
    double shift = a.NormInf();
    
    // создаем единичную матрицу E
    Matrix<double> e(n, n);
    for (size_t i = 0; i < n; ++i) {
        e(i, i) = 1.0;
    }
    
    // B = A - mu * E
    Matrix<double> b = a - shift * e;
    
    // применяем степенной метод к B
    EigenSolverResult result_b = PowerMethodMax(b, epsilon, max_iter);
    
    // восстанавливаем собственное число A: lambda_A = lambda_B + mu
    result_b.eigenvalue += shift;
    
    return result_b;
}

/**
 * @brief вычисление невязки для собственного числа и вектора
 * @param a матрица A
 * @param eigenvalue собственное число
 * @param eigenvector собственный вектор
 * @return невязка ||A*x - lambda*x||_2 / ||x||_2
 */
double ComputeResidual(const Matrix<double>& a, double eigenvalue, const std::vector<double>& eigenvector) {
    std::vector<double> a_x = a * eigenvector;
    std::vector<double> lambda_x = eigenvalue * eigenvector;
    std::vector<double> residual_vec = a_x - lambda_x;
    return VecNorm2(residual_vec) / VecNorm2(eigenvector);
}

// --- вспомогательные функции ---

/**
 * @brief генерация случайной матрицы возмущения с заданной нормой Фробениуса
 * @param n размерность матрицы
 * @param target_norm желаемая норма Фробениуса
 * @param seed seed для генератора случайных чисел
 * @return матрица возмущения с нормой, близкой к target_norm
 * @details генерирует случайную матрицу с нормальным распределением,
 *          затем нормирует ее до заданной нормы
 */
Matrix<double> GeneratePerturbationMatrix(size_t n, double target_norm, unsigned int seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    
    Matrix<double> pert(n, n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            pert(i, j) = dist(gen);
        }
    }
    
    // нормируем до заданной нормы
    double current_norm = pert.NormFrobenius();
    if (current_norm > 1e-15) {
        double scale = target_norm / current_norm;
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                pert(i, j) *= scale;
            }
        }
    }
    
    return pert;
}

/**
 * @brief сравнение двух собственных векторов с учетом знака
 * @param v1 первый собственный вектор
 * @param v2 второй собственный вектор
 * @return норма разности векторов после нормировки и учета знака
 * @details собственный вектор определен с точностью до скалярного множителя,
 *          поэтому нормализуем оба вектора и учитываем знак через скалярное произведение
 */
double CompareEigenvectors(const std::vector<double>& v1, const std::vector<double>& v2) {
    double norm1 = VecNorm2(v1);
    double norm2 = VecNorm2(v2);
    
    if (norm1 < 1e-15 || norm2 < 1e-15) {
        return 1e15; // защита от деления на ноль
    }
    
    // нормализуем векторы
    std::vector<double> u1(v1.size()), u2(v2.size());
    for (size_t i = 0; i < v1.size(); ++i) {
        u1[i] = v1[i] / norm1;
        u2[i] = v2[i] / norm2;
    }
    
    // учитываем знак: если скалярное произведение отрицательное, инвертируем один вектор
    double dot = VecDotProduct(u1, u2);
    if (dot < 0) {
        for (size_t i = 0; i < u2.size(); ++i) {
            u2[i] = -u2[i];
        }
    }
    
    // вычисляем норму разности
    std::vector<double> diff = u1 - u2;
    return VecNorm2(diff);
}

/**
 * @brief сохранение результатов эксперимента по отделимости в CSV
 * @param results вектор результатов
 * @param filename имя файла
 */
void SaveSeparabilityToCSV(const std::vector<SeparabilityResult>& results, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "не удалось открыть файл " << filename << "\n";
        return;
    }
    
    file << "separability_ratio;iterations;eigenvalue;residual\n";
    for (const auto& r : results) {
        file << std::scientific << std::setprecision(6)
             << r.separability_ratio << ";"
             << r.iterations << ";"
             << r.eigenvalue << ";"
             << r.residual << "\n";
    }
    
    file.close();
}

/**
 * @brief сохранение результатов эксперимента по точности в CSV
 * @param results вектор результатов
 * @param filename имя файла
 */
void SaveAccuracyToCSV(const std::vector<AccuracyResult>& results, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "не удалось открыть файл " << filename << "\n";
        return;
    }
    
    file << "target_epsilon;actual_error;actual_error_vec;iterations;residual\n";
    for (const auto& r : results) {
        file << std::scientific << std::setprecision(6)
             << r.target_epsilon << ";"
             << r.actual_error << ";"
             << r.actual_error_vec << ";"
             << r.iterations << ";"
             << r.residual << "\n";
    }
    
    file.close();
}

/**
 * @brief сохранение результатов эксперимента по устойчивости в CSV
 * @param results вектор результатов
 * @param filename имя файла
 */
void SaveStabilityToCSV(const std::vector<StabilityResult>& results, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "не удалось открыть файл " << filename << "\n";
        return;
    }
    
    file << "perturbation_norm;eigenvalue_error;eigenvector_error;skew_coefficient;separability_gap;converged\n";
    for (const auto& r : results) {
        file << std::scientific << std::setprecision(6)
             << r.perturbation_norm << ";"
             << r.eigenvalue_error << ";"
             << r.eigenvector_error << ";"
             << r.skew_coefficient << ";"
             << r.separability_gap << ";"
             << (r.converged ? "1" : "0") << "\n";
    }
    
    file.close();
}

// --- функции экспериментов ---

/**
 * @brief эксперимент 1: влияние отделимости на сходимость (метод со сдвигом)
 * @details фиксируем lambda_n (минимальное), варьируем lambda_{n-1} (второе с конца),
 *          приближая его к lambda_n. остальные lambda_1..lambda_{n-2} фиксированы (большие).
 *          отношение отделимости для метода со сдвигом: q = |lambda_{n-1} - mu| / |lambda_n - mu|.
 *          точность epsilon = 1e-12.
 *          результаты сохраняются в ./csv/separability_experiment.csv
 */
void RunExperiment1() {
    std::cout << "=== эксперимент 1: влияние отделимости (метод со сдвигом) ===\n";
    
    constexpr size_t n = MATRIX_SIZE;
    constexpr double lambda_min = 1.0;
    
    // фиксированные lambda_1..lambda_{n-2}
    std::vector<double> other_eigenvalues = {100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0};
    
    // явный массив значений lambda_{n-1} для захвата плохой отделимости
    std::vector<double> lambda_prev_min_values = {9.0, 7.0, 5.0, 3.0, 2.0, 1.5, 1.2, 1.1};
    
    std::vector<SeparabilityResult> results;
    
    for (double lambda_prev_min : lambda_prev_min_values) {
        // формируем полный вектор собственных чисел
        std::vector<double> eigenvalues(n);
        for (size_t i = 0; i < other_eigenvalues.size(); ++i) {
            eigenvalues[i] = other_eigenvalues[i];
        }
        eigenvalues[n - 2] = lambda_prev_min;
        eigenvalues[n - 1] = lambda_min;
        
        // генерируем симметричную матрицу
        Matrix<double> q = GenerateOrthogonalMatrix(n, 42);
        Matrix<double> lambda_mat = GenerateDiagonalMatrix(eigenvalues);
        Matrix<double> a = GenerateSymmetricMatrix(q, lambda_mat);
        
        // вычисляем сдвиг mu = ||A||_inf
        double mu = a.NormInf();
        
        // отношение отделимости для метода со сдвигом
        double separability_ratio = std::abs(lambda_prev_min - mu) / std::abs(lambda_min - mu);
        
        // применяем степенной метод со сдвигом
        EigenSolverResult solver_result = PowerMethodMinWithShift(a, DEFAULT_EPSILON, MAX_ITERATIONS);
        
        // сохраняем результат
        SeparabilityResult exp_result;
        exp_result.separability_ratio = separability_ratio;
        exp_result.iterations = solver_result.iterations;
        exp_result.eigenvalue = solver_result.eigenvalue;
        exp_result.residual = solver_result.residual;
        results.push_back(exp_result);
        
        std::cout << "lambda_{n-1} = " << lambda_prev_min 
                  << ", ratio = " << exp_result.separability_ratio
                  << ", iterations = " << solver_result.iterations
                  << ", converged = " << (solver_result.converged ? "yes" : "no") << "\n";
    }
    
    SaveSeparabilityToCSV(results, "./csv/separability_experiment.csv");
    std::cout << "результаты сохранены в ./csv/separability_experiment.csv\n\n";
}

/**
 * @brief эксперимент 2: проверка точности от заданной epsilon (метод со сдвигом)
 * @details фиксируем матрицу с известными собственными числами,
 *          варьируем epsilon от 1e-1 до 1e-15.
 *          для каждого epsilon применяем степенной метод со сдвигом и вычисляем фактическую ошибку.
 *          результаты сохраняются в ./csv/accuracy_experiment.csv
 */
void RunExperiment2() {
    std::cout << "=== эксперимент 2: проверка точности (метод со сдвигом) ===\n";
    
    constexpr size_t n = MATRIX_SIZE;
    std::vector<double> eigenvalues = {100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 1.0};
    double exact_lambda_min = eigenvalues.back();
    
    // генерируем симметричную матрицу
    Matrix<double> q = GenerateOrthogonalMatrix(n, 42);
    Matrix<double> lambda_mat = GenerateDiagonalMatrix(eigenvalues);
    Matrix<double> a = GenerateSymmetricMatrix(q, lambda_mat);
    
    // точный собственный вектор для минимального СЧ — последний столбец Q
    std::vector<double> exact_eigenvector(n);
    for (size_t i = 0; i < n; ++i) {
        exact_eigenvector[i] = q(i, n - 1);
    }
    
    std::vector<AccuracyResult> results;
    
    // варьируем epsilon от 1e-1 до 1e-15
    for (int exp = -1; exp >= -15; --exp) {
        double epsilon = std::pow(10.0, exp);
        
        // применяем степенной метод со сдвигом
        EigenSolverResult solver_result = PowerMethodMinWithShift(a, epsilon, MAX_ITERATIONS);
        
        // вычисляем фактическую ошибку СЧ
        double actual_error = std::abs(solver_result.eigenvalue - exact_lambda_min);
        
        // вычисляем фактическую ошибку СВ (НОВОЕ)
        double actual_error_vec = CompareEigenvectors(solver_result.eigenvector, exact_eigenvector);
        
        // сохраняем результат
        AccuracyResult exp_result;
        exp_result.target_epsilon = epsilon;
        exp_result.actual_error = actual_error;
        exp_result.actual_error_vec = actual_error_vec;
        exp_result.iterations = solver_result.iterations;
        exp_result.residual = solver_result.residual;
        results.push_back(exp_result);
        
        std::cout << "epsilon = " << epsilon 
                  << ", lambda_error = " << actual_error
                  << ", vec_error = " << actual_error_vec
                  << ", iterations = " << solver_result.iterations << "\n";
    }
    
    SaveAccuracyToCSV(results, "./csv/accuracy_experiment.csv");
    std::cout << "результаты сохранены в ./csv/accuracy_experiment.csv\n\n";
}

/**
 * @brief эксперимент 3: устойчивость при возмущении матрицы (симметричный случай, метод со сдвигом)
 * @details фиксируем матрицу с известными собственными числами,
 *          вносим возмущение с разной нормой (от 1e-2 до 1e-8).
 *          для каждого возмущения применяем степенной метод со сдвигом и вычисляем ошибку.
 *          результаты сохраняются в ./csv/stability_experiment.csv
 */
void RunExperiment3() {
    std::cout << "=== эксперимент 3: устойчивость при возмущении (симметричный случай) ===\n";
    
    constexpr size_t n = MATRIX_SIZE;
    std::vector<double> eigenvalues = {100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 1.0};
    double exact_lambda_min = eigenvalues.back();
    
    // генерируем симметричную матрицу
    Matrix<double> q = GenerateOrthogonalMatrix(n, 42);
    Matrix<double> lambda_mat = GenerateDiagonalMatrix(eigenvalues);
    Matrix<double> a = GenerateSymmetricMatrix(q, lambda_mat);
    
    // получаем точный собственный вектор для минимального СЧ (последний столбец Q)
    std::vector<double> exact_eigenvector(n);
    for (size_t i = 0; i < n; ++i) {
        exact_eigenvector[i] = q(i, n - 1);
    }
    
    std::vector<StabilityResult> results;
    
    // варьируем норму возмущения от 1e-2 до 1e-8
    for (int exp = -2; exp >= -8; --exp) {
        double pert_norm = std::pow(10.0, exp);
        
        // генерируем возмущение
        Matrix<double> delta_a = GeneratePerturbationMatrix(n, pert_norm, 123);
        
        // возмущенная матрица A_pert = A + delta_A
        Matrix<double> a_pert = a + delta_a;
        
        // применяем степенной метод со сдвигом к возмущенной матрице
        EigenSolverResult solver_result = PowerMethodMinWithShift(a_pert, DEFAULT_EPSILON, MAX_ITERATIONS);
        
        // вычисляем ошибки
        double eigenvalue_error = std::abs(solver_result.eigenvalue - exact_lambda_min);
        double eigenvector_error = CompareEigenvectors(solver_result.eigenvector, exact_eigenvector);
        
        // сохраняем результат (для симметричной матрицы коэффициент перекоса mu = 1)
        StabilityResult exp_result;
        exp_result.perturbation_norm = pert_norm;
        exp_result.eigenvalue_error = eigenvalue_error;
        exp_result.eigenvector_error = eigenvector_error;
        exp_result.skew_coefficient = 1.0; // для симметричной матрицы
        exp_result.separability_gap = eigenvalues[n - 2] - eigenvalues[n - 1]; // зазор |lambda_n - lambda_{n-1}|
        results.push_back(exp_result);
        
        std::cout << "pert_norm = " << pert_norm 
                  << ", lambda_error = " << eigenvalue_error
                  << ", vec_error = " << eigenvector_error << "\n";
    }
    
    SaveStabilityToCSV(results, "./csv/stability_experiment.csv");
    std::cout << "результаты сохранены в ./csv/stability_experiment.csv\n\n";
}

/**
 * @brief эксперимент 4: влияние коэффициента перекоса и отделимости на устойчивость
 * @details фиксируем собственные числа, варьируем число обусловленности матрицы S
 *          (от 1 до 10000) и зазор между lambda_n и lambda_{n-1} (от 10 до 0.1).
 *          для каждого значения генерируем несимметричную матрицу,
 *          вносим возмущение, применяем степенной метод со сдвигом и вычисляем ошибку.
 *          также вычисляем коэффициент перекоса mu_p.
 *          результаты сохраняются в ./csv/skew_separability_experiment.csv
 */
/**
 * @brief эксперимент 4: влияние коэффициента перекоса и отделимости на устойчивость
 * @details фиксируем собственные числа, варьируем число обусловленности матрицы S
 *          (от 1 до 1000) и зазор между lambda_n и lambda_{n-1} (от 10 до 0.1).
 *          для каждого значения генерируем несимметричную матрицу,
 *          вносим возмущение с фиксированной абсолютной нормой, применяем степенной метод со сдвигом и вычисляем ошибку.
 *          также вычисляем коэффициент перекоса mu_p.
 *          результаты сохраняются в ./csv/skew_separability_experiment.csv
 */
void RunExperiment4() {
    std::cout << "=== эксперимент 4: влияние коэффициента перекоса и отделимости ===\n";
    
    constexpr size_t n = MATRIX_SIZE;
    
    // генерируем две разные ортогональные матрицы (разные seed)
    Matrix<double> q1 = GenerateOrthogonalMatrix(n, 42);
    Matrix<double> q2 = GenerateOrthogonalMatrix(n, 137);
    
    std::vector<StabilityResult> results;
    
    // варьируем число обусловленности S и зазор между lambda_n и lambda_{n-1}
    std::vector<double> condition_numbers = {1.0, 10.0, 100.0, 500.0};
    std::vector<double> separability_gaps = {10.0, 5.0, 1.0, 0.5, 0.1};
    
    for (double cond_num : condition_numbers) {
        for (double sep_gap : separability_gaps) {
            // формируем вектор собственных чисел
            std::vector<double> eigenvalues(n);
            for (size_t i = 0; i < n - 2; ++i) {
                eigenvalues[i] = 100.0 - static_cast<double>(i) * 10.0; // lambda_1..lambda_{n-2}
            }
            eigenvalues[n - 2] = 1.0 + sep_gap; // lambda_{n-1}
            eigenvalues[n - 1] = 1.0; // lambda_n (фиксировано)
            
            Matrix<double> lambda_mat = GenerateDiagonalMatrix(eigenvalues);
            
            // генерируем несимметричную матрицу
            Matrix<double> a = GenerateNonSymmetricMatrix(q1, q2, lambda_mat, cond_num);
            
            // создаем матрицу S для вычисления коэффициента перекоса
            Matrix<double> d(n, n);
            for (size_t i = 0; i < n; ++i) {
                d(i, i) = 1.0 + static_cast<double>(i) * (cond_num - 1.0) / static_cast<double>(n - 1);
            }
            Matrix<double> temp = q1 * d;
            Matrix<double> s = temp * q2;
            
            // вычисляем коэффициент перекоса для последнего собственного числа (минимального)
            double skew_coeff = ComputeSkewCoefficient(s, n - 1);
            
            // точный собственный вектор для минимального СЧ — последний столбец S
            std::vector<double> exact_eigenvector(n);
            for (size_t i = 0; i < n; ++i) {
                exact_eigenvector[i] = s(i, n - 1);
            }
            
            // вносим возмущение с ФИКСИРОВАННОЙ абсолютной нормой (без масштабирования)
            constexpr double pert_norm = 1e-4;
            Matrix<double> delta_a = GeneratePerturbationMatrix(n, pert_norm, 456);
            Matrix<double> a_pert = a + delta_a;
            
            // применяем степенной метод со сдвигом к возмущенной матрице
            EigenSolverResult solver_result = PowerMethodMinWithShift(a_pert, DEFAULT_EPSILON, MAX_ITERATIONS);
            
            // вычисляем ошибки
            double eigenvalue_error = std::abs(solver_result.eigenvalue - eigenvalues[n - 1]);
            double eigenvector_error = CompareEigenvectors(solver_result.eigenvector, exact_eigenvector);
            
            // сохраняем результат
            StabilityResult exp_result;
            exp_result.perturbation_norm = pert_norm;
            exp_result.eigenvalue_error = eigenvalue_error;
            exp_result.eigenvector_error = eigenvector_error;
            exp_result.skew_coefficient = skew_coeff;
            exp_result.separability_gap = sep_gap;
            exp_result.converged = solver_result.converged;
            results.push_back(exp_result);
            
            std::cout << "cond(S) = " << cond_num 
                      << ", sep_gap = " << sep_gap
                      << ", mu_p = " << skew_coeff
                      << ", lambda_error = " << eigenvalue_error
                      << ", vec_error = " << eigenvector_error
                      << ", converged = " << (solver_result.converged ? "yes" : "no") << "\n";
        }
    }
    
    SaveStabilityToCSV(results, "./csv/skew_separability_experiment.csv");
    std::cout << "результаты сохранены в ./csv/skew_separability_experiment.csv\n\n";
}

/**
 * @brief демонстрация поиска максимального и минимального собственных чисел
 * @details для матрицы 3x3 с известными собственными числами
 *          выводим результаты степенного метода с нормировкой и со сдвигом
 */
void RunDemo() {
    std::cout << "=== демонстрация: поиск максимального и минимального СЧ ===\n";
    
    // матрица 3x3 с собственными числами 10, 5, 2
    std::vector<double> eigenvalues = {10.0, 5.0, 2.0};
    Matrix<double> q = GenerateOrthogonalMatrix(3, 42);
    Matrix<double> lambda_mat = GenerateDiagonalMatrix(eigenvalues);
    Matrix<double> a = GenerateSymmetricMatrix(q, lambda_mat);
    
    std::cout << "матрица A:\n";
    a.Print();
    
    // поиск максимального СЧ (обычный степенной метод)
    EigenSolverResult max_result = PowerMethodMax(a, 1e-10, 1000);
    std::cout << "максимальное СЧ: " << max_result.eigenvalue 
              << " (точное: 10.0)\n";
    std::cout << "число итераций: " << max_result.iterations << "\n\n";
    
    // поиск минимального СЧ со сдвигом
    EigenSolverResult min_result = PowerMethodMinWithShift(a, 1e-10, 1000);
    std::cout << "минимальное СЧ: " << min_result.eigenvalue 
              << " (точное: 2.0)\n";
    std::cout << "число итераций: " << min_result.iterations << "\n\n";
}

// --- главная функция ---

int main() {
    std::setlocale(LC_ALL, "ru_RU.UTF-8");
    
    std::cout << "лабораторная работа 6: алгебраическая проблема собственных значений\n";
    std::cout << "размерность матрицы: " << MATRIX_SIZE << "\n\n";
    
    // демонстрация поиска максимального и минимального СЧ
    RunDemo();
    
    // запуск экспериментов
    RunExperiment1(); // влияние отделимости (метод со сдвигом)
    RunExperiment2(); // проверка точности (метод со сдвигом)
    RunExperiment3(); // устойчивость при возмущении (симметричный случай)
    RunExperiment4(); // влияние коэффициента перекоса и отделимости
    
    std::cout << "все эксперименты завершены\n";
    
    return 0;
}