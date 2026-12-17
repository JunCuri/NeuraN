#include "../../include/training/MeanSquaredError.h"
#include "../../include/exceptions/NetworkException.h"

Scalar meanSquaredError(const Vector& prediction, const Vector& target) {
    if (prediction.size() != target.size())
        throw SizeMismatchException(target.size(), prediction.size());

    Scalar sum {};

    for (std::size_t i = 0; i < prediction.size(); ++i) {
        auto difference = prediction[i] - target[i];
        sum += difference * difference;
    }

    return sum / static_cast<Scalar>(prediction.size());
}

Vector meanSquaredErrorGradient(const Vector& prediction, const Vector& target) {
    if (prediction.size() != target.size())
        throw SizeMismatchException(target.size(), prediction.size());

    Vector gradient(prediction.size());

    for (std::size_t i = 0; i < prediction.size(); ++i)
        gradient[i] = 2.0 * (prediction[i] - target[i]) / static_cast<Scalar>(prediction.size());

    return gradient;
}
