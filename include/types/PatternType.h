#pragma once

#include <string>

enum class PatternType {
    ARITHMETIC, GEOMETRIC, QUADRATIC, FIBONACCI, REPEATING
};

inline std::string string(PatternType type) {
    switch(type) {
        case PatternType::ARITHMETIC:
            return "ARITHMETIC";
        case PatternType::GEOMETRIC:
            return "GEOMETRIC";
        case PatternType::QUADRATIC:
            return "QUADRATIC";
        case PatternType::FIBONACCI:
            return "FIBONACCI";
        case PatternType::REPEATING:
            return "REPEATING";
    }

    return "";
}
