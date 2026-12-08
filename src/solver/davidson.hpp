#pragma once

#include "base/text.hpp"
#include "linalg/dense_factorization.hpp"
#include "linalg/host.hpp"
#include "linalg/orientation.hpp"
#include "solver/eigensolver.hpp"
#include "solver/local_linear_algebra.hpp"
#include "solver/vector_projection.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis::solver {

struct DavidsonParams {
    int max_iterations = davidson_default_max_iterations;
    double tolerance = 1.0e-12;
    double breakdown_tolerance = 64.0 * std::numeric_limits<double>::epsilon();
    std::optional<std::size_t> workspace_bytes;
};

namespace davidson_detail {

inline void canonicalize_clusters(std::span<const double> eigenvalues,
                                  std::vector<double>& eigenvectors, std::size_t dimension) {
    constexpr double factor = 64.0 * std::numeric_limits<double>::epsilon();
    std::size_t begin = 0U;
    while (begin < dimension) {
        std::size_t end = begin + 1U;
        double scale = std::max(1.0, std::abs(eigenvalues[begin]));
        while (end < dimension) {
            scale = std::max(scale, std::abs(eigenvalues[end]));
            if (eigenvalues[end] - eigenvalues[begin] > factor * scale)
                break;
            ++end;
        }
        const std::size_t cluster = end - begin;
        if (cluster == 1U) {
            (void)vm::linalg::orient_positive(
                std::span<double>(eigenvectors.data() + begin * dimension, dimension));
            begin = end;
            continue;
        }

        const auto canonical = canonical_eigenspace(
            vm::linalg::submatrix(
                vm::linalg::column_major_view(eigenvectors.data(), dimension, dimension), 0U, begin,
                dimension, cluster),
            "Davidson projected problem", begin);
        for (std::size_t k = 0U; k < cluster; ++k)
            std::copy_n(canonical.data() + k * dimension, dimension,
                        eigenvectors.data() + (begin + k) * dimension);
        begin = end;
    }
}

// y += sum_i c[i] xs[i]: in one call where the operations combine, else axpy by axpy.
template <class Vector, class Ops>
void combine(const Ops& ops, std::span<const double> c, std::span<const Vector* const> xs,
             Vector& y) {
    if constexpr (CombineOps<Ops, Vector>) {
        ops.combine(c, xs, y);
    } else {
        for (std::size_t i = 0U; i < xs.size(); ++i)
            ops.axpy(c[i], *xs[i], y);
    }
}
// A new vector sum_i c[i] block[i] and its image sum_i c[i] images[i] (c strided by 1).
template <class Vector, class Ops>
std::pair<Vector, Vector> combined(const Ops& ops, std::span<const double> c,
                                   std::span<const Vector> block, std::span<const Vector> images,
                                   const Vector& like) {
    std::vector<const Vector*> xs, ys;
    for (std::size_t i = 0U; i < c.size(); ++i) {
        xs.push_back(&block[i]);
        ys.push_back(&images[i]);
    }
    Vector vector = ops.zero_like(like);
    Vector image = ops.zero_like(like);
    combine(ops, c, std::span<const Vector* const>(xs), vector);
    combine(ops, c, std::span<const Vector* const>(ys), image);
    return {std::move(vector), std::move(image)};
}

template <class Vector, class Ops, class Projection>
void orthonormalize(Vector& vector, Vector* applied, std::span<const Vector> basis,
                    std::span<const Vector> extra, std::span<const Vector> applied_basis,
                    std::span<const Vector> applied_extra, const Ops& ops,
                    const Projection& projection, double breakdown_tolerance,
                    double preorthogonal_norm) {
    // Classical Gram-Schmidt, twice: every overlap at once, then one combination.
    std::vector<const Vector*> vectors;
    for (const auto& entry : basis)
        vectors.push_back(&entry);
    for (const auto& entry : extra)
        vectors.push_back(&entry);
    std::vector<double> coefficients(vectors.size());
    for (int pass = 0; pass < 2; ++pass) {
        if (!vectors.empty())
            ops.dots(std::span<const Vector* const>(vectors), vector,
                     std::span<double>(coefficients));
        const auto subtract = [&](std::span<const Vector> block, std::span<const Vector> images,
                                  std::size_t offset) {
            std::vector<double> negated;
            std::vector<const Vector*> xs, ys;
            for (std::size_t i = 0U; i < block.size(); ++i) {
                if (!std::isfinite(coefficients[offset + i]))
                    throw std::runtime_error("Davidson orthogonalization is non-finite: overlap " +
                                             vm::base::text(coefficients[offset + i]) +
                                             " with basis vector " + vm::base::text(offset + i) +
                                             " of " + vm::base::text(coefficients.size()) +
                                             ", pass " + vm::base::text(pass));
                negated.push_back(-coefficients[offset + i]);
                xs.push_back(&block[i]);
                if (applied != nullptr) // images hold one per block vector only then
                    ys.push_back(&images[i]);
            }
            combine(ops, std::span<const double>(negated), std::span<const Vector* const>(xs),
                    vector);
            if (applied != nullptr)
                combine(ops, std::span<const double>(negated), std::span<const Vector* const>(ys),
                        *applied);
        };
        subtract(basis, applied_basis, 0U);
        subtract(extra, applied_extra, basis.size());
    }
    projection.project(vector);
    if (applied != nullptr)
        projection.project(*applied);
    const double norm_squared = ops.dot(vector, vector);
    if (!std::isfinite(norm_squared) || norm_squared < 0.0)
        throw std::runtime_error("Davidson vector norm is invalid: squared norm " +
                                 vm::base::text(norm_squared) +
                                 " after orthogonalization against " +
                                 vm::base::text(basis.size() + extra.size()) + " vectors");
    const double norm = std::sqrt(norm_squared);
    if (norm <= breakdown_tolerance * std::max(1.0, preorthogonal_norm))
        throw ProjectedVectorCollapsed(
            "Davidson direction collapsed: norm " + vm::base::text(norm) +
            " <= breakdown tolerance " + vm::base::text(breakdown_tolerance) +
            " x max(1, preorthogonal norm " + vm::base::text(preorthogonal_norm) + ")");
    ops.scale(1.0 / norm, vector);
    if (applied != nullptr)
        ops.scale(1.0 / norm, *applied);
}

} // namespace davidson_detail

// Deterministic thick-restarted lowest-k Davidson. Iterations count accepted
// basis vectors and therefore effective-H applications; restarts transform the
// cached basis/images and consume no applications. Convergence requires every absolute
// Ritz residual norm to be at most tolerance after normalizing its Ritz vector.
template <class Vector, class Ops, class ApplyOp, class PreconditionOp,
          class Projection = IdentityProjection<Vector>>
    requires DavidsonVectorOps<Ops, Vector> && BatchedDotOps<Ops, Vector> &&
             InPlaceApply<ApplyOp, Vector> && Preconditioner<PreconditionOp, Vector> &&
             VectorProjection<Projection, Vector>
EigensolverResult<Vector>
davidson_lowest(std::span<const Vector> initial, ApplyOp&& apply, PreconditionOp&& precondition,
                const Ops& ops, DavidsonParams params = {}, const Projection& projection = {}) {
    const std::size_t nroots = initial.size();
    if (nroots == 0U || params.max_iterations < 1 || !std::isfinite(params.tolerance) ||
        params.tolerance <= 0.0 || !std::isfinite(params.breakdown_tolerance) ||
        params.breakdown_tolerance <= 0.0 ||
        (params.workspace_bytes && *params.workspace_bytes == 0U))
        throw std::invalid_argument(
            "Davidson controls are invalid: roots " + vm::base::text(nroots) + ", max_iterations " +
            vm::base::text(params.max_iterations) + ", tolerance " +
            vm::base::text(params.tolerance) + ", breakdown_tolerance " +
            vm::base::text(params.breakdown_tolerance) + ", workspace_bytes " +
            (params.workspace_bytes ? vm::base::text(*params.workspace_bytes) : "unset"));
    if (static_cast<std::size_t>(params.max_iterations) < nroots)
        throw std::invalid_argument(
            "Davidson capacity is smaller than the root count: max_iterations " +
            vm::base::text(params.max_iterations) + ", roots " + vm::base::text(nroots));
    const std::size_t vector_bytes = ops.storage_bytes(initial.front());
    if (vector_bytes == 0U || vector_bytes % sizeof(double) != 0U)
        throw std::invalid_argument(
            "Davidson vector storage is invalid: " + vm::base::text(vector_bytes) +
            " bytes, need a nonzero multiple of " + vm::base::text(sizeof(double)));
    for (const auto& vector : initial)
        if (ops.storage_bytes(vector) != vector_bytes)
            throw std::invalid_argument(
                "Davidson initial layouts differ: " + vm::base::text(ops.storage_bytes(vector)) +
                " bytes against " + vm::base::text(vector_bytes));
    const auto exact_dimension =
        std::min(projection.allowed_dimension(), vector_bytes / sizeof(double));
    if (exact_dimension == 0U)
        throw ConstraintComplementExhausted("exhausted local constraint complement");
    if (nroots > exact_dimension)
        throw std::invalid_argument("Davidson root count exceeds the vector dimension: roots " +
                                    vm::base::text(nroots) + ", dimension " +
                                    vm::base::text(exact_dimension));
    const auto capacity =
        davidson_basis_capacity(static_cast<std::size_t>(params.max_iterations), exact_dimension,
                                nroots, vector_bytes, params.workspace_bytes);
    const auto max_projected_elements = checked_davidson_multiply(capacity, capacity);
    if (max_projected_elements > std::vector<double>{}.max_size())
        throw std::length_error(
            "Davidson projected matrix exceeds container capacity: capacity " +
            vm::base::text(capacity) + "^2 = " + vm::base::text(max_projected_elements) +
            " elements, limit " + vm::base::text(std::vector<double>{}.max_size()));

    std::vector<Vector> basis;
    std::vector<Vector> applied_basis;
    int niterations = 0;
    for (const auto& seed : initial) {
        Vector vector = ops.clone(seed);
        projection.project(vector);
        const double pre_squared = ops.dot(vector, vector);
        if (!std::isfinite(pre_squared) || pre_squared < 0.0)
            throw std::invalid_argument("Davidson initial vector has invalid norm: squared norm " +
                                        vm::base::text(pre_squared) + " after projection");
        if (projection.rank() > 0U && std::sqrt(pre_squared) <= params.breakdown_tolerance)
            throw ProjectedVectorCollapsed(
                "projected Davidson initial direction collapsed: projected norm " +
                vm::base::text(std::sqrt(pre_squared)) + " <= breakdown tolerance " +
                vm::base::text(params.breakdown_tolerance) + ", projection rank " +
                vm::base::text(projection.rank()));
        if (pre_squared == 0.0)
            throw std::invalid_argument(
                "Davidson initial vector has invalid norm: zero squared norm after projection, " +
                vm::base::text(basis.size()) + " initial vectors accepted before it");
        if (basis.empty()) {
            ops.scale(1.0 / std::sqrt(pre_squared), vector);
        } else {
            try {
                davidson_detail::orthonormalize<Vector>(vector, nullptr, basis, {}, {}, {}, ops,
                                                        projection, params.breakdown_tolerance,
                                                        std::sqrt(pre_squared));
            } catch (const ProjectedVectorCollapsed&) {
                throw ProjectedVectorCollapsed(
                    "Davidson initial block collapsed: initial vector after " +
                    vm::base::text(basis.size()) + " accepted, projected norm " +
                    vm::base::text(std::sqrt(pre_squared)));
            }
        }
        basis.push_back(std::move(vector));
        applied_basis.push_back(ops.zero_like(basis.back()));
        apply(basis.back(), applied_basis.back());
        projection.project(applied_basis.back());
        ++niterations;
    }

    std::size_t nrestarts = 0U;
    std::size_t max_nbasis_vectors = basis.size();
    // Basis/image pairs are immutable between block appends. Cache their projected products,
    // but rebuild after a thick restart replaces those pairs.
    DynamicProjectedCache projected_cache;
    std::size_t cached_dimension = 0U;
    double cached_maximum_asymmetry = 0.0;
    double cached_projected_scale = 1.0;
    // Ritz vectors/images/residuals, up to R-1 prior corrections, and the two
    // simultaneously live Olsen inverse vectors can coexist. Gram repair can
    // raise this observed peak to five full root blocks.
    std::size_t max_nwork_vectors = checked_davidson_add(checked_davidson_multiply(4U, nroots), 1U);
    while (true) {
        const std::size_t dimension = basis.size();
        max_nbasis_vectors = std::max(max_nbasis_vectors, dimension);
        projected_cache.grow(dimension);
        if (cached_dimension >= dimension && cached_dimension != 0U)
            throw std::logic_error("Davidson projected cache dimension mismatch: basis dimension " +
                                   vm::base::text(dimension) + ", cached dimension " +
                                   vm::base::text(cached_dimension) + ", iteration " +
                                   vm::base::text(niterations));
        {
            std::vector<const Vector*> vectors;
            std::vector<double> products(dimension);
            const auto store = [&](std::size_t row, std::size_t column, double value) {
                if (!std::isfinite(value))
                    throw std::runtime_error("Davidson projected matrix is non-finite: element (" +
                                             vm::base::text(row) + ", " + vm::base::text(column) +
                                             ") is " + vm::base::text(value) + ", iteration " +
                                             vm::base::text(niterations));
                projected_cache(row, column) = value;
                cached_projected_scale = std::max(cached_projected_scale, std::abs(value));
            };
            for (std::size_t column = 0U; column < cached_dimension; ++column)
                vectors.push_back(&applied_basis[column]);
            for (std::size_t row = cached_dimension; row < dimension; ++row) {
                if (!vectors.empty())
                    ops.dots(std::span<const Vector* const>(vectors), basis[row],
                             std::span<double>(products).first(cached_dimension));
                for (std::size_t column = 0U; column < cached_dimension; ++column)
                    store(row, column, products[column]);
            }
            vectors.clear();
            for (const auto& vector : basis)
                vectors.push_back(&vector);
            for (std::size_t column = cached_dimension; column < dimension; ++column) {
                ops.dots(std::span<const Vector* const>(vectors), applied_basis[column],
                         std::span<double>(products));
                for (std::size_t row = 0U; row < dimension; ++row)
                    store(row, column, products[row]);
            }
        }
        for (std::size_t column = 0U; column < dimension; ++column)
            for (std::size_t row = 0U; row < column; ++row)
                if (cached_dimension == 0U || row >= cached_dimension ||
                    column >= cached_dimension) {
                    const double lhs = projected_cache(row, column);
                    const double rhs = projected_cache(column, row);
                    cached_maximum_asymmetry =
                        std::max(cached_maximum_asymmetry, std::abs(lhs - rhs));
                }
        cached_dimension = dimension;
        if (cached_maximum_asymmetry > 1.0e-10 * cached_projected_scale)
            throw std::runtime_error(
                "Davidson projected matrix is materially asymmetric: maximum asymmetry " +
                vm::base::text(cached_maximum_asymmetry) + " > 1e-10 x scale " +
                vm::base::text(cached_projected_scale) + ", dimension " +
                vm::base::text(dimension));

        std::vector<double> projected(checked_davidson_multiply(dimension, dimension), 0.0);
        for (std::size_t column = 0U; column < dimension; ++column)
            for (std::size_t row = 0U; row < dimension; ++row)
                projected[row + column * dimension] = projected_cache(row, column);
        for (std::size_t column = 0U; column < dimension; ++column)
            for (std::size_t row = 0U; row < column; ++row) {
                const double symmetric = 0.5 * (projected[row + column * dimension] +
                                                projected[column + row * dimension]);
                projected[row + column * dimension] = symmetric;
                projected[column + row * dimension] = symmetric;
            }
        std::vector<double> eigenvalues(dimension, 0.0);
        vm::linalg::symmetric_eigenvectors_upper(
            vm::linalg::column_major_view(projected.data(), dimension, dimension),
            vm::linalg::view(eigenvalues));
        if (std::any_of(eigenvalues.begin(), eigenvalues.end(),
                        [](double value) { return !std::isfinite(value); }))
            throw std::runtime_error(
                "Davidson projected eigensolve failed: non-finite eigenvalue in a " +
                vm::base::text(dimension) + "x" + vm::base::text(dimension) +
                " projected matrix, iteration " + vm::base::text(niterations));
        if (nroots > 1U) {
            davidson_detail::canonicalize_clusters(eigenvalues, projected, dimension);
        } else {
            // A single root must stay the actual lowest Ritz vector, even when another
            // projected eigenvalue is within rounding distance: mixing it changes its residual.
            for (std::size_t column = 0U; column < dimension; ++column)
                (void)vm::linalg::orient_positive(
                    std::span<double>(projected).subspan(column * dimension, dimension));
        }

        std::vector<Vector> ritz;
        std::vector<Vector> applied_ritz;
        std::vector<Vector> residual_vectors;
        std::vector<double> values(nroots, 0.0);
        std::vector<double> residuals(nroots, 0.0);
        ritz.reserve(nroots);
        applied_ritz.reserve(nroots);
        residual_vectors.reserve(nroots);
        bool converged = true;
        for (std::size_t root = 0U; root < nroots; ++root) {
            auto [vector, image] = davidson_detail::combined(
                ops, std::span<const double>(projected).subspan(root * dimension, dimension),
                std::span<const Vector>(basis), std::span<const Vector>(applied_basis),
                basis.front());
            projection.project(vector);
            projection.project(image);
            const double norm_squared = ops.dot(vector, vector);
            if (!std::isfinite(norm_squared) || norm_squared <= 0.0)
                throw std::runtime_error("Davidson Ritz vector has invalid norm: root " +
                                         vm::base::text(root) + ", squared norm " +
                                         vm::base::text(norm_squared) + ", basis dimension " +
                                         vm::base::text(dimension));
            const double inverse_norm = 1.0 / std::sqrt(norm_squared);
            ops.scale(inverse_norm, vector);
            ops.scale(inverse_norm, image);
            const double theta = ops.dot(vector, image);
            if (!std::isfinite(theta))
                throw std::runtime_error("Davidson Ritz value is non-finite: root " +
                                         vm::base::text(root) + ", value " + vm::base::text(theta) +
                                         ", basis dimension " + vm::base::text(dimension));
            Vector residual = ops.clone(image);
            ops.axpy(-theta, vector, residual);
            projection.project(residual);
            const double residual_squared = ops.dot(residual, residual);
            if (!std::isfinite(residual_squared) || residual_squared < 0.0)
                throw std::runtime_error("Davidson residual norm is invalid: root " +
                                         vm::base::text(root) + ", squared norm " +
                                         vm::base::text(residual_squared));
            const double residual_norm = std::sqrt(residual_squared);
            values[root] = theta;
            residuals[root] = residual_norm;
            converged &= residual_norm <= params.tolerance;
            ritz.push_back(std::move(vector));
            applied_ritz.push_back(std::move(image));
            residual_vectors.push_back(std::move(residual));
        }
        std::vector<double> ritz_gram(checked_davidson_multiply(nroots, nroots), 0.0);
        double maximum_gram_error = 0.0;
        for (std::size_t column = 0U; column < nroots; ++column)
            for (std::size_t row = 0U; row < nroots; ++row) {
                const double value = ops.dot(ritz[row], ritz[column]);
                if (!std::isfinite(value))
                    throw std::runtime_error("Davidson Ritz Gram is non-finite: element (" +
                                             vm::base::text(row) + ", " + vm::base::text(column) +
                                             ") is " + vm::base::text(value));
                ritz_gram[row + column * nroots] = value;
                maximum_gram_error =
                    std::max(maximum_gram_error, std::abs(value - (row == column ? 1.0 : 0.0)));
            }
        const double gram_tolerance = 64.0 * std::numeric_limits<double>::epsilon() * nroots;
        if (maximum_gram_error > gram_tolerance) {
            // Old Ritz vectors/images/residuals stay alive while repaired Ritz
            // vectors and images are constructed: five root blocks coexist.
            max_nwork_vectors = std::max(max_nwork_vectors, checked_davidson_multiply(5U, nroots));
            std::vector<double> gram_eigenvalues(nroots, 0.0);
            vm::linalg::symmetric_eigenvectors_upper(
                vm::linalg::column_major_view(ritz_gram.data(), nroots, nroots),
                vm::linalg::view(gram_eigenvalues));
            if (gram_eigenvalues.front() <= gram_tolerance)
                throw std::runtime_error(
                    "Davidson Ritz Gram repair failed: smallest Gram eigenvalue " +
                    vm::base::text(gram_eigenvalues.front()) + " <= tolerance " +
                    vm::base::text(gram_tolerance));
            auto scaled_eigenvectors = ritz_gram;
            std::vector<double> transform(checked_davidson_multiply(nroots, nroots), 0.0);
            for (std::size_t column = 0U; column < nroots; ++column)
                vm::linalg::scale(1.0 / std::sqrt(gram_eigenvalues[column]),
                                  vm::linalg::VectorView<double>{
                                      scaled_eigenvectors.data() + column * nroots, nroots});
            vm::linalg::gemm(
                1.0, vm::linalg::column_major_view(scaled_eigenvectors.data(), nroots, nroots),
                vm::linalg::transpose(
                    vm::linalg::column_major_view(ritz_gram.data(), nroots, nroots)),
                0.0, vm::linalg::column_major_view(transform.data(), nroots, nroots));
            std::vector<Vector> repaired;
            std::vector<Vector> repaired_images;
            repaired.reserve(nroots);
            repaired_images.reserve(nroots);
            for (std::size_t root = 0U; root < nroots; ++root) {
                auto [vector, image] = davidson_detail::combined(
                    ops, std::span<const double>(transform).subspan(root * nroots, nroots),
                    std::span<const Vector>(ritz), std::span<const Vector>(applied_ritz),
                    ritz.front());
                projection.project(vector);
                projection.project(image);
                const double norm_squared = ops.dot(vector, vector);
                if (!std::isfinite(norm_squared) || norm_squared <= 0.0)
                    throw std::runtime_error("Davidson repaired Ritz norm is invalid: root " +
                                             vm::base::text(root) + ", squared norm " +
                                             vm::base::text(norm_squared));
                const double inverse_norm = 1.0 / std::sqrt(norm_squared);
                ops.scale(inverse_norm, vector);
                ops.scale(inverse_norm, image);
                repaired.push_back(std::move(vector));
                repaired_images.push_back(std::move(image));
            }
            ritz = std::move(repaired);
            applied_ritz = std::move(repaired_images);
            converged = true;
            for (std::size_t root = 0U; root < nroots; ++root) {
                values[root] = ops.dot(ritz[root], applied_ritz[root]);
                if (!std::isfinite(values[root]))
                    throw std::runtime_error("Davidson repaired Ritz value is invalid: root " +
                                             vm::base::text(root) + ", value " +
                                             vm::base::text(values[root]));
                residual_vectors[root] = ops.clone(applied_ritz[root]);
                ops.axpy(-values[root], ritz[root], residual_vectors[root]);
                projection.project(residual_vectors[root]);
                const double squared = ops.dot(residual_vectors[root], residual_vectors[root]);
                if (!std::isfinite(squared) || squared < 0.0)
                    throw std::runtime_error("Davidson repaired residual norm is invalid: root " +
                                             vm::base::text(root) + ", squared norm " +
                                             vm::base::text(squared));
                residuals[root] = std::sqrt(squared);
                converged &= residuals[root] <= params.tolerance;
            }
        }
        for (std::size_t root = 0U; root < nroots; ++root)
            for (std::size_t later = root + 1U; later < nroots; ++later)
                if (values[later] < values[root]) {
                    std::swap(values[root], values[later]);
                    std::swap(ritz[root], ritz[later]);
                    std::swap(applied_ritz[root], applied_ritz[later]);
                    std::swap(residuals[root], residuals[later]);
                    std::swap(residual_vectors[root], residual_vectors[later]);
                }
        if (converged)
            return {std::move(values),
                    std::move(ritz),
                    std::move(residuals),
                    niterations,
                    nrestarts,
                    max_nbasis_vectors,
                    max_nwork_vectors,
                    SolveStatus::converged};
        if (niterations >= params.max_iterations)
            return {std::move(values),
                    std::move(ritz),
                    std::move(residuals),
                    niterations,
                    nrestarts,
                    max_nbasis_vectors,
                    max_nwork_vectors,
                    SolveStatus::max_iterations};

        if (capacity == nroots)
            return {std::move(values),
                    std::move(ritz),
                    std::move(residuals),
                    niterations,
                    nrestarts,
                    max_nbasis_vectors,
                    max_nwork_vectors,
                    SolveStatus::breakdown};

        if (dimension == capacity) {
            const std::size_t nretained_vectors = davidson_retained_count(capacity, nroots);
            max_nwork_vectors =
                std::max(max_nwork_vectors,
                         checked_davidson_add(checked_davidson_multiply(3U, nroots),
                                              checked_davidson_multiply(2U, nretained_vectors)));
            std::vector<Vector> retained_vectors;
            std::vector<Vector> retained_images;
            retained_vectors.reserve(nretained_vectors);
            retained_images.reserve(nretained_vectors);
            for (std::size_t root = 0U; root < nretained_vectors; ++root) {
                auto [vector, image] = davidson_detail::combined(
                    ops, std::span<const double>(projected).subspan(root * dimension, dimension),
                    std::span<const Vector>(basis), std::span<const Vector>(applied_basis),
                    basis.front());
                projection.project(vector);
                projection.project(image);
                const double pre_squared = ops.dot(vector, vector);
                davidson_detail::orthonormalize<Vector>(
                    vector, &image, retained_vectors, {}, retained_images, {}, ops, projection,
                    params.breakdown_tolerance, std::sqrt(std::max(0.0, pre_squared)));
                retained_vectors.push_back(std::move(vector));
                retained_images.push_back(std::move(image));
            }
            basis = std::move(retained_vectors);
            applied_basis = std::move(retained_images);
            projected_cache.clear();
            cached_dimension = 0U;
            cached_maximum_asymmetry = 0.0;
            cached_projected_scale = 1.0;
            ++nrestarts;
        }

        std::vector<Vector> corrections;
        corrections.reserve(nroots);
        for (std::size_t root = 0U;
             root < nroots && basis.size() + corrections.size() < capacity &&
             niterations + static_cast<int>(corrections.size()) < params.max_iterations;
             ++root) {
            if (residuals[root] <= params.tolerance)
                continue;
            Vector correction = [&]() -> Vector {
                if constexpr (RitzAwarePreconditioner<PreconditionOp, Vector>)
                    return precondition(residual_vectors[root], values[root], ritz[root]);
                else
                    return precondition(residual_vectors[root], values[root]);
            }();
            projection.project(correction);
            double pre_squared = ops.dot(correction, correction);
            if (!std::isfinite(pre_squared) || pre_squared < 0.0)
                throw std::runtime_error("Davidson correction norm is invalid: root " +
                                         vm::base::text(root) + ", squared norm " +
                                         vm::base::text(pre_squared));
            try {
                davidson_detail::orthonormalize<Vector>(
                    correction, nullptr, basis, corrections, {}, {}, ops, projection,
                    params.breakdown_tolerance, std::sqrt(pre_squared));
            } catch (const ProjectedVectorCollapsed&) {
                correction = ops.clone(residual_vectors[root]);
                pre_squared = ops.dot(correction, correction);
                try {
                    davidson_detail::orthonormalize<Vector>(
                        correction, nullptr, basis, corrections, {}, {}, ops, projection,
                        params.breakdown_tolerance, std::sqrt(std::max(0.0, pre_squared)));
                } catch (const ProjectedVectorCollapsed&) {
                    // Another root's accepted correction can span this residual
                    // direction. Fail only when the whole block has no expansion.
                    continue;
                }
            }
            corrections.push_back(std::move(correction));
        }
        if (corrections.empty())
            return {std::move(values),
                    std::move(ritz),
                    std::move(residuals),
                    niterations,
                    nrestarts,
                    max_nbasis_vectors,
                    max_nwork_vectors,
                    SolveStatus::breakdown};
        for (auto& correction : corrections) {
            basis.push_back(std::move(correction));
            applied_basis.push_back(ops.zero_like(basis.back()));
            apply(basis.back(), applied_basis.back());
            projection.project(applied_basis.back());
            ++niterations;
        }
    }
}

// ||H x - eigenvalue x|| / ||x||, from `applied` = H x, which becomes the residual; infinity
// for a zero x, which has no relative residual.
template <typename Vector, typename Ops>
[[nodiscard]] double relative_residual_norm(const Vector& x, double eigenvalue, Vector& applied,
                                            const Ops& ops) {
    ops.axpy(-eigenvalue, x, applied);
    const auto norm_squared = ops.dot(x, x);
    return norm_squared > 0.0 ? std::sqrt(ops.dot(applied, applied) / norm_squared)
                              : std::numeric_limits<double>::infinity();
}

// Compute one independent residual assessment for a projected Ritz vector.
// The supplied apply callable is invoked exactly once. This is intentionally
// separate from the Davidson iteration so the session-level residual gate can
// retain its existing apply accounting.
template <typename Vector, typename Ops, typename ApplyOp, typename Projection>
    requires DavidsonVectorOps<Ops, Vector> && InPlaceApply<ApplyOp, Vector> &&
             VectorProjection<Projection, Vector>
[[nodiscard]] double projected_independent_residual_norm(const Vector& ritz, double eigenvalue,
                                                         ApplyOp&& apply, const Ops& ops,
                                                         const Projection& projection) {
    if (!std::isfinite(eigenvalue))
        throw std::invalid_argument("projected residual eigenvalue is nonfinite: " +
                                    vm::base::text(eigenvalue));
    Vector checked_ritz = ops.clone(ritz);
    projection.project(checked_ritz);
    const double norm_squared = ops.dot(checked_ritz, checked_ritz);
    if (!std::isfinite(norm_squared) || norm_squared <= 0.0)
        throw std::runtime_error("projected residual Ritz norm is invalid: squared norm " +
                                 vm::base::text(norm_squared));
    Vector residual = ops.zero_like(checked_ritz);
    std::invoke(std::forward<ApplyOp>(apply), checked_ritz, residual);
    projection.project(residual);
    ops.axpy(-eigenvalue, checked_ritz, residual);
    projection.project(residual);
    const double residual_squared = ops.dot(residual, residual);
    if (!std::isfinite(residual_squared) || residual_squared < 0.0)
        throw std::runtime_error("projected independent residual norm is invalid: squared norm " +
                                 vm::base::text(residual_squared));
    const double ratio = residual_squared / norm_squared;
    if (!std::isfinite(ratio) || ratio < 0.0)
        throw std::runtime_error("projected independent residual norm is invalid: ratio " +
                                 vm::base::text(ratio) + " of squared residual " +
                                 vm::base::text(residual_squared) + " to squared Ritz norm " +
                                 vm::base::text(norm_squared));
    return std::sqrt(ratio);
}

} // namespace vibemaquis::solver
