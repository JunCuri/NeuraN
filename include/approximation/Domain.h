#pragma once

#include <cstddef>
#include <random>
#include "../types/Vector.h"

class Domain {
    public:
        Domain(Vector lower_bounds, Vector upper_bounds);

        Vector randomPoint(std::mt19937& generator) const;
        Vector diagonalPoint(Scalar position) const;

        std::size_t dimensionCount() const;

    private:
        Vector _lower_bounds;
        Vector _upper_bounds;
};
