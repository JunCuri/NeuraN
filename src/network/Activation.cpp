#include "../../include/network/Activation.h"

#include <cmath>

Scalar activate(ActivationType type, Scalar weighted_sum) {
    switch(type) {
        case ActivationType::IDENTITY:
            return weighted_sum;
        case ActivationType::SIGMOID:
            return 1.0 / (1.0 + std::exp(-weighted_sum));
        case ActivationType::TANH:
            return std::tanh(weighted_sum);
        case ActivationType::RELU:
            return weighted_sum > 0.0 ? weighted_sum : 0.0;
    }

    return weighted_sum;
}

Scalar activationDerivative(ActivationType type, Scalar weighted_sum) {
    auto activated = activate(type, weighted_sum);

    switch(type) {
        case ActivationType::IDENTITY:
            return 1.0;
        case ActivationType::SIGMOID:
            return activated * (1.0 - activated);
        case ActivationType::TANH:
            return 1.0 - activated * activated;
        case ActivationType::RELU:
            return weighted_sum > 0.0 ? 1.0 : 0.0;
    }

    return 1.0;
}
