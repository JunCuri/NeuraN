#include "../../include/training/Dataset.h"

#include <utility>

void Dataset::insert(Sample&& sample) {
    _samples.push_back(std::move(sample));
}

const Sample& Dataset::get(std::size_t index) const {
    return _samples.at(index);
}

std::size_t Dataset::sampleCount() const {
    return _samples.size();
}
