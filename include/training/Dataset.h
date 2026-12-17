#pragma once

#include <cstddef>
#include <vector>
#include "../types/Vector.h"

struct Sample {
    Vector _input;
    Vector _target;
};

class Dataset {
    public:
        Dataset() = default;

        void insert(Sample&&);

        const Sample& get(std::size_t) const;

        std::size_t sampleCount() const;

    private:
        std::vector<Sample> _samples;
};
