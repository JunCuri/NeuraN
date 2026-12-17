#pragma once

#include <cstddef>
#include <functional>
#include <random>
#include "Dataset.h"
#include "../network/NeuralNetwork.h"
#include "../types/Vector.h"

struct TrainingSettings {
    std::size_t _epochs { 1000 };
    std::size_t _batch_size { 32 };
    Scalar _initial_learning_rate { 0.01 };
    Scalar _final_learning_rate { 0.0001 };
};

using ProgressCallback = std::function<void(std::size_t epoch, Scalar loss)>;

class Trainer {
    public:
        explicit Trainer(const TrainingSettings& settings);

        void train(
            NeuralNetwork& network,
            const Dataset& dataset,
            std::mt19937& generator,
            const ProgressCallback& on_epoch = nullptr
        ) const;

    private:
        TrainingSettings _settings;

        Scalar learningRateAt(std::size_t epoch) const;
};
