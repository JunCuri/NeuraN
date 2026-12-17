#include "../../include/approximation/Domain.h"

#include <cmath>
#include <utility>
#include "../../include/exceptions/TrainingException.h"

Domain::Domain(Vector lower_bounds, Vector upper_bounds)
: _lower_bounds(std::move(lower_bounds))
, _upper_bounds(std::move(upper_bounds))
{
    if (_lower_bounds.empty() || _lower_bounds.size() != _upper_bounds.size())
        throw InvalidDomainException("every dimension needs a lower and an upper bound");

    for (std::size_t i = 0; i < _lower_bounds.size(); ++i) {
        if (!std::isfinite(_lower_bounds[i]) || !std::isfinite(_upper_bounds[i]))
            throw InvalidDomainException("bounds must be finite");

        if (_lower_bounds[i] >= _upper_bounds[i])
            throw InvalidDomainException("lower bound must be below the upper bound");
    }
}

Vector Domain::randomPoint(std::mt19937& generator) const {
    Vector point(dimensionCount());

    for (std::size_t i = 0; i < point.size(); ++i) {
        std::uniform_real_distribution<Scalar> distribution(_lower_bounds[i], _upper_bounds[i]);
        point[i] = distribution(generator);
    }

    return point;
}

Vector Domain::diagonalPoint(Scalar position) const {
    Vector point(dimensionCount());

    for (std::size_t i = 0; i < point.size(); ++i)
        point[i] = std::lerp(_lower_bounds[i], _upper_bounds[i], position);

    return point;
}

std::size_t Domain::dimensionCount() const {
    return _lower_bounds.size();
}
