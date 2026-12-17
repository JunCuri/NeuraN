#pragma once

#include <vector>
#include "../types/Vector.h"

class Normalizer {
    public:
        Normalizer() = default;

        void fit(const std::vector<Vector>& points);

        Vector normalize(const Vector& point) const;
        Vector denormalize(const Vector& point) const;

    private:
        Vector _means;
        Vector _deviations;
};
