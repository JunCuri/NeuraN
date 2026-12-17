#include "../../include/approximation/Normalizer.h"

#include <cmath>
#include "../../include/exceptions/NetworkException.h"
#include "../../include/exceptions/TrainingException.h"

void Normalizer::fit(const std::vector<Vector>& points) {
    if (points.empty())
        throw EmptyDatasetException();

    auto dimension_count = points.front().size();
    auto point_count = static_cast<Scalar>(points.size());

    Vector means(dimension_count);
    Vector deviations(dimension_count);

    for (const auto& point : points) {
        if (point.size() != dimension_count)
            throw SizeMismatchException(dimension_count, point.size());

        for (std::size_t i = 0; i < dimension_count; ++i)
            means[i] += point[i] / point_count;
    }

    for (const auto& point : points) {
        for (std::size_t i = 0; i < dimension_count; ++i)
            deviations[i] += (point[i] - means[i]) * (point[i] - means[i]) / point_count;
    }

    for (auto& deviation : deviations) {
        deviation = std::sqrt(deviation);

        if (deviation == 0.0)
            deviation = 1.0;
    }

    _means = means;
    _deviations = deviations;
}

Vector Normalizer::normalize(const Vector& point) const {
    if (point.size() != _means.size())
        throw SizeMismatchException(_means.size(), point.size());

    Vector result(point.size());

    for (std::size_t i = 0; i < point.size(); ++i)
        result[i] = (point[i] - _means[i]) / _deviations[i];

    return result;
}

Vector Normalizer::denormalize(const Vector& point) const {
    if (point.size() != _means.size())
        throw SizeMismatchException(_means.size(), point.size());

    Vector result(point.size());

    for (std::size_t i = 0; i < point.size(); ++i)
        result[i] = point[i] * _deviations[i] + _means[i];

    return result;
}
