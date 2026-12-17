#pragma once

#include <cstddef>
#include "../types/Vector.h"

struct ParameterBlock {
    explicit ParameterBlock(std::size_t count)
    : _values(count)
    , _gradients(count)
    {}

    Vector _values;
    Vector _gradients;
};
