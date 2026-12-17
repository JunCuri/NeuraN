#pragma once

#include <cstddef>
#include <random>
#include <vector>
#include "../types/PatternType.h"
#include "../types/Vector.h"

const std::vector<PatternType>& allPatternTypes();

Vector randomPattern(PatternType type, std::size_t length, std::mt19937& generator);
