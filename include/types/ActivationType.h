#pragma once

#include <string>

enum class ActivationType {
    IDENTITY, SIGMOID, TANH, RELU
};

inline std::string string(ActivationType type) {
    switch(type) {
        case ActivationType::IDENTITY:
            return "IDENTITY";
        case ActivationType::SIGMOID:
            return "SIGMOID";
        case ActivationType::TANH:
            return "TANH";
        case ActivationType::RELU:
            return "RELU";
    }

    return "";
}
