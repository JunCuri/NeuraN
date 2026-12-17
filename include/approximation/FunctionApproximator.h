#pragma once

#include <cstddef>
#include <optional>
#include <random>
#include <vector>
#include "Domain.h"
#include "Normalizer.h"
#include "../network/NeuralNetwork.h"
#include "../training/Trainer.h"
#include "../types/ActivationType.h"
#include "../types/NeuronCount.h"
#include "../types/TargetFunction.h"
#include "../types/Vector.h"

struct ApproximatorSettings {
    std::vector<NeuronCount> _hidden_layers { 32, 32 };
    ActivationType _activation { ActivationType::TANH };
    std::size_t _sample_count { 1000 };
    TrainingSettings _training {};
    unsigned int _seed { 42 };
};

struct ApproximationError {
    Scalar _mean {};
    Scalar _maximum {};
};

class FunctionApproximator {
    public:
        FunctionApproximator(TargetFunction function, Domain domain, ApproximatorSettings settings = {});

        void train(const ProgressCallback& on_epoch = nullptr);

        Vector evaluate(const Vector& input) const;

        ApproximationError measureError(std::size_t point_count);

    private:
        TargetFunction _function;
        Domain _domain;
        ApproximatorSettings _settings;
        std::mt19937 _generator;

        Normalizer _input_normalizer;
        Normalizer _output_normalizer;
        std::optional<NeuralNetwork> _network;

        Vector computeTarget(const Vector& input) const;
        Dataset prepareDataset();
        NeuralNetwork buildNetwork(NeuronCount output_size);
};
