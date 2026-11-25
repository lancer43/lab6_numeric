#pragma once
#include <vector>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <stdexcept>

/**
 * @brief шаблонный класс матрицы для численных методов
 * @details хранит элементы в row-major порядке, поддерживает базовые операции
 * @tparam T тип элементов матрицы (обычно double)
 */
template <typename T>
class Matrix {
public:
    /**
     * @brief конструктор по умолчанию
     * @details создает пустую матрицу 0x0
     */
    Matrix() = default;
    
    /**
     * @brief конструктор матрицы заданного размера
     * @param r количество строк
     * @param c количество столбцов
     * @details инициализирует все элементы нулями
     */
    Matrix(size_t r, size_t c);
    
    /**
     * @brief конструктор матрицы из вектора
     * @param r количество строк
     * @param c количество столбцов
     * @param v вектор элементов размером r*c
     * @throws std::invalid_argument если размер вектора не совпадает с r*c
     */
    Matrix(size_t r, size_t c, const std::vector<T>& v);

    /**
     * @brief получение количества строк
     * @return количество строк матрицы
     */
    size_t GetRows() const;
    
    /**
     * @brief получение количества столбцов
     * @return количество столбцов матрицы
     */
    size_t GetCols() const;

    /**
     * @brief доступ к элементу матрицы (константная версия)
     * @param i индекс строки
     * @param j индекс столбца
     * @return ссылка на элемент матрицы
     */
    const T& operator() (size_t i, size_t j) const;
    
    /**
     * @brief доступ к элементу матрицы (неконстантная версия)
     * @param i индекс строки
     * @param j индекс столбца
     * @return ссылка на элемент матрицы
     */
    T& operator() (size_t i, size_t j);

    /**
     * @brief вычисление бесконечной нормы матрицы
     * @return максимальная сумма модулей элементов по строкам
     */
    T NormInf() const;
    
    /**
     * @brief вычисление нормы фробениуса матрицы
     * @return квадратный корень из суммы квадратов всех элементов
     */
    double NormFrobenius() const;
    
    /**
     * @brief транспонирование матрицы
     * @return новая матрица, являющаяся транспонированной копией
     */
    Matrix Transpose() const;
    
    /**
     * @brief вычисление обратной матрицы
     * @return обратная матрица
     * @throws std::runtime_error если матрица не квадратная или вырожденная
     * @details решает систему a * x_i = e_i для каждого столбца единичной матрицы
     */
    Matrix Inverse() const;

    /**
     * @brief решение слау методом гаусса с выбором главного элемента по строкам
     * @param b вектор правой части
     * @return вектор решения x
     * @throws std::runtime_error если матрица не квадратная или вырожденная
     */
    std::vector<T> SolveGaussByRow(std::vector<T> b) const;
    
    /**
     * @brief решение слау методом гивенса
     * @param b вектор правой части
     * @return вектор решения x
     * @throws std::runtime_error если матрица не квадратная или вырожденная
     */
    std::vector<T> SolveGivens(std::vector<T> b) const;

    /**
     * @brief умножение матрицы на вектор
     * @param v вектор размером cols
     * @return вектор размером rows
     */
    std::vector<T> operator*(const std::vector<T>& v) const;
    
    /**
     * @brief умножение матрицы на матрицу
     * @param other правая матрица размером cols x other.cols
     * @return матрица размером rows x other.cols
     * @throws std::invalid_argument если размерности не согласованы
     */
    Matrix operator*(const Matrix& other) const;
    
    /**
     * @brief вывод матрицы в stdout
     */
    void Print() const;

private:
    size_t rows = 0;
    size_t cols = 0;
    std::vector<T> m; // элементы матрицы в row-major порядке
};

template <typename T>
Matrix<T>::Matrix(size_t r, size_t c) : rows(r), cols(c) {
    m.resize(r * c, T{});
}

template <typename T>
Matrix<T>::Matrix(size_t r, size_t c, const std::vector<T>& v) : rows(r), cols(c) {
    if (v.size() != r * c) {
        throw std::invalid_argument("размер матрицы не совпадает с размером переданного массива");
    }
    m.resize(r * c, T{});
    for (size_t i = 0; i != r * c; ++i) {
        m[i] = v[i];
    }
}

template <typename T>
size_t Matrix<T>::GetRows() const {
    return rows;
}

template <typename T>
size_t Matrix<T>::GetCols() const {
    return cols;
}

template <typename T>
const T& Matrix<T>::operator() (size_t i, size_t j) const {
    return m[cols * i + j];
}

template <typename T>
T& Matrix<T>::operator() (size_t i, size_t j) {
    return m[cols * i + j];
}

template <typename T>
T Matrix<T>::NormInf() const {
    T res = T{};
    for (size_t i = 0; i != this->GetRows(); ++i) {
        T sum = T{};
        for (size_t j = 0; j != this->GetCols(); ++j) {
            sum += std::abs((*this)(i, j));
        }
        res = std::max(res, sum);
    }
    return res;
}

template <typename T>
double Matrix<T>::NormFrobenius() const {
    double sum_sq = 0.0;
    for (size_t i = 0; i != this->GetRows(); ++i) {
        for (size_t j = 0; j != this->GetCols(); ++j) {
            double val = static_cast<double>((*this)(i, j));
            sum_sq += val * val;
        }
    }
    return std::sqrt(sum_sq);
}

template <typename T>
Matrix<T> Matrix<T>::Transpose() const {
    Matrix<T> res(cols, rows);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            res(j, i) = (*this)(i, j);
        }
    }
    return res;
}

template <typename T>
Matrix<T> Matrix<T>::Inverse() const {
    if (rows != cols) {
        throw std::runtime_error("матрица должна быть квадратной для вычисления обратной");
    }
    size_t n = rows;
    Matrix<T> inv(n, n);
    
    // решаем систему a * x_i = e_i для каждого столбца i единичной матрицы
    for (size_t i = 0; i < n; ++i) {
        std::vector<T> e_i(n, T{});
        e_i[i] = T{1};
        std::vector<T> col_i = this->SolveGaussByRow(e_i);
        for (size_t j = 0; j < n; ++j) {
            inv(j, i) = col_i[j];
        }
    }
    return inv;
}

template <typename T>
std::vector<T> Matrix<T>::SolveGaussByRow(std::vector<T> b) const {
    if (rows != cols) {
        throw std::runtime_error("матрица должна быть квадратной");
    }
    if (b.size() != rows) {
        throw std::runtime_error("размер вектора b не совпадает с размерностью матрицы");
    }
    size_t n = rows;
    Matrix<T> a(*this); // копия матрицы чтобы не менять оригинал
    std::vector<size_t> perm(n); // массив перестановок
    for (size_t i = 0; i < n; ++i) {
        perm[i] = i;
    }
    
    for (size_t k = 0; k < n; ++k) {
        size_t max_col = k;
        T max_val = std::abs(a(k, k));
        for (size_t j = k + 1; j < n; ++j) {
            if (std::abs(a(k, j)) > max_val) {
                max_val = std::abs(a(k, j));
                max_col = j;
            }
        }
        if (max_val < T{1e-12}) {
            throw std::runtime_error("матрица вырождена или близка к вырожденной");
        }
        if (max_col != k) {
            for (size_t i = 0; i < n; ++i) {
                std::swap(a(i, k), a(i, max_col));
            }
            std::swap(perm[k], perm[max_col]);
        }
        T pivot = a(k, k);
        for (size_t j = k; j < n; ++j) {
            a(k, j) /= pivot;
        }
        b[k] /= pivot;
        for (size_t i = k + 1; i < n; ++i) {
            T factor = a(i, k);
            for (size_t j = k; j < n; ++j) {
                a(i, j) -= factor * a(k, j);
            }
            b[i] -= factor * b[k];
        }
    }
    
    std::vector<T> x(n);
    for (long long i = static_cast<long long>(n) - 1; i >= 0; --i) {
        x[i] = b[i];
        for (size_t j = i + 1; j < n; ++j) {
            x[i] -= a(i, j) * x[j];
        }
    }
    
    std::vector<T> result(n);
    for (size_t i = 0; i < n; ++i) {
        result[perm[i]] = x[i];
    }
    return result;
}

template <typename T>
std::vector<T> Matrix<T>::SolveGivens(std::vector<T> b) const {
    if (rows != cols) {
        throw std::runtime_error("матрица должна быть квадратной");
    }
    if (b.size() != rows) {
        throw std::runtime_error("размер вектора b не совпадает с размерностью матрицы");
    }
    Matrix<T> a(*this);
    for (size_t k = 0; k < cols - 1; ++k) {
        for (size_t i = k + 1; i < rows; ++i) {
            if (std::abs(a(i, k)) < T{1e-15}) {
                continue;
            }
            T r = std::hypot(a(k, k), a(i, k));
            T c = a(k, k) / r;
            T s = a(i, k) / r;
            for (size_t j = k; j < cols; ++j) {
                T temp_k = c * a(k, j) + s * a(i, j);
                T temp_i = -s * a(k, j) + c * a(i, j);
                a(k, j) = temp_k;
                a(i, j) = temp_i;
            }
            T temp_bk = c * b[k] + s * b[i];
            T temp_bi = -s * b[k] + c * b[i];
            b[k] = temp_bk;
            b[i] = temp_bi;
        }
    }
    std::vector<T> x(rows);
    for (long long i = static_cast<long long>(rows) - 1; i >= 0; --i) {
        T sum = b[i];
        for (size_t j = i + 1; j < rows; ++j) {
            sum -= a(i, j) * x[j];
        }
        if (std::abs(a(i, i)) < T{1e-15}) {
            throw std::runtime_error("матрица вырождена или близка к вырожденной");
        }
        x[i] = sum / a(i, i);
    }
    return x;
}

template <typename T>
std::vector<T> Matrix<T>::operator*(const std::vector<T>& v) const {
    std::vector<T> result(rows, T{});
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            result[i] += (*this)(i, j) * v[j];
        }
    }
    return result;
}

template <typename T>
Matrix<T> Matrix<T>::operator*(const Matrix<T>& other) const {
    if (this->cols != other.rows) {
        throw std::invalid_argument("размерности матриц не согласованы для умножения");
    }
    Matrix<T> res(this->rows, other.cols);
    for (size_t i = 0; i < this->rows; ++i) {
        for (size_t j = 0; j < other.cols; ++j) {
            T sum = T{};
            for (size_t k = 0; k < this->cols; ++k) {
                sum += (*this)(i, k) * other(k, j);
            }
            res(i, j) = sum;
        }
    }
    return res;
}

template <typename T>
void Matrix<T>::Print() const {
    for (size_t i = 0; i != this->GetRows(); ++i) {
        for (size_t j = 0; j != this->GetCols(); ++j) {
            std::cout << (*this)(i, j) << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}

/**
 * @brief сложение двух матриц
 * @param m1 первая матрица
 * @param m2 вторая матрица
 * @return матрица-сумма
 * @throws std::invalid_argument если размерности не совпадают
 */
template <typename T>
Matrix<T> operator+ (const Matrix<T>& m1, const Matrix<T>& m2) {
    if (m1.GetRows() != m2.GetRows() || m1.GetCols() != m2.GetCols()) {
        throw std::invalid_argument("размерности матриц не совпадают для сложения");
    }
    Matrix<T> res(m1.GetRows(), m1.GetCols());
    for (size_t i = 0; i < m1.GetRows(); ++i) {
        for (size_t j = 0; j < m1.GetCols(); ++j) {
            res(i, j) = m1(i, j) + m2(i, j);
        }
    }
    return res;
}

/**
 * @brief вычитание двух матриц
 * @param m1 первая матрица
 * @param m2 вторая матрица
 * @return матрица-разность
 * @throws std::invalid_argument если размерности не совпадают
 */
template <typename T>
Matrix<T> operator- (const Matrix<T>& m1, const Matrix<T>& m2) {
    if (m1.GetRows() != m2.GetRows() || m1.GetCols() != m2.GetCols()) {
        throw std::invalid_argument("размерности матриц не совпадают для вычитания");
    }
    Matrix<T> res(m1.GetRows(), m1.GetCols());
    for (size_t i = 0; i < m1.GetRows(); ++i) {
        for (size_t j = 0; j < m1.GetCols(); ++j) {
            res(i, j) = m1(i, j) - m2(i, j);
        }
    }
    return res;
}

/**
 * @brief умножение матрицы на скаляр
 * @param m1 матрица
 * @param num скаляр
 * @return матрица, умноженная на скаляр
 */
template <typename T>
Matrix<T> operator* (const Matrix<T>& m1, const T num) {
    Matrix<T> res(m1);
    for (size_t i = 0; i < m1.GetRows(); ++i) {
        for (size_t j = 0; j < m1.GetCols(); ++j) {
            res(i, j) = m1(i, j) * num;
        }
    }
    return res;
}

/**
 * @brief умножение скаляра на матрицу
 * @param num скаляр
 * @param m1 матрица
 * @return матрица, умноженная на скаляр
 */
template <typename T>
Matrix<T> operator* (const T num, const Matrix<T>& m1) {
    return m1 * num;
}

/**
 * @brief сложение двух векторов
 * @param a первый вектор
 * @param b второй вектор
 * @return вектор-сумма
 * @throws std::invalid_argument если размеры не совпадают
 */
template <typename T>
std::vector<T> operator+(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("размеры векторов не совпадают для сложения");
    }
    std::vector<T> result(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        result[i] = a[i] + b[i];
    }
    return result;
}

/**
 * @brief вычитание двух векторов
 * @param a первый вектор
 * @param b второй вектор
 * @return вектор-разность
 * @throws std::invalid_argument если размеры не совпадают
 */
template <typename T>
std::vector<T> operator-(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("размеры векторов не совпадают для вычитания");
    }
    std::vector<T> result(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        result[i] = a[i] - b[i];
    }
    return result;
}

/**
 * @brief умножение вектора на скаляр
 * @param v1 вектор
 * @param num скаляр
 * @return вектор, умноженный на скаляр
 */
template <typename T>
std::vector<T> operator*(const std::vector<T>& v1, const T num) {
    std::vector<T> res(v1);
    for (size_t i = 0; i < res.size(); ++i) {
        res[i] *= num;
    }
    return res;
}

/**
 * @brief умножение скаляра на вектор
 * @param num скаляр
 * @param v1 вектор
 * @return вектор, умноженный на скаляр
 */
template <typename T>
std::vector<T> operator*(const T num, const std::vector<T>& v1) {
    return v1 * num;
}

/**
 * @brief вычисление бесконечной нормы вектора
 * @param v вектор
 * @return максимальный модуль элемента вектора
 */
template <typename T>
T VecNormInf(const std::vector<T>& v) {
    T max_val = T{};
    for (const auto& x : v) {
        max_val = std::max(max_val, std::abs(x));
    }
    return max_val;
}

/**
 * @brief вычисление 2-нормы вектора
 * @param v вектор
 * @return квадратный корень из суммы квадратов элементов
 */
template <typename T>
double VecNorm2(const std::vector<T>& v) {
    double sum = 0.0;
    for (const auto& x : v) {
        double val = static_cast<double>(x);
        sum += val * val;
    }
    return std::sqrt(sum);
}

/**
 * @brief вычисление скалярного произведения двух векторов
 * @param a первый вектор
 * @param b второй вектор
 * @return скалярное произведение
 * @throws std::invalid_argument если размеры векторов не совпадают
 */
template <typename T>
double VecDotProduct(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("размеры векторов не совпадают для скалярного произведения");
    }
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}