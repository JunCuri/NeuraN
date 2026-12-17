#pragma once

#include <cstddef>
#include <optional>
#include <random>
#include <vector>
#include "../network/NeuralNetwork.h"
#include "../training/Dataset.h"
#include "../training/Trainer.h"
#include "../types/ActivationType.h"
#include "../types/NeuronCount.h"
#include "../types/PatternType.h"
#include "../types/Vector.h"

struct PredictorSettings {
    std::size_t _window_size { 6 };
    std::vector<NeuronCount> _hidden_layers { 32, 32 };
    ActivationType _activation { ActivationType::TANH };
    std::size_t _sample_count { 20000 };
    TrainingSettings _training { ._epochs = 100 };
    unsigned int _seed { 42 };
};

class PatternPredictor {
    public:
        explicit PatternPredictor(PredictorSettings settings = {});

        void train(const ProgressCallback& on_epoch = nullptr);

        Scalar guessNext(const Vector& sequence) const;

        Scalar measureError(PatternType type, std::size_t pattern_count);

        std::size_t getWindowSize() const;

    private:
        PredictorSettings _settings;
        std::mt19937 _generator;

        std::optional<NeuralNetwork> _network;

        Dataset prepareDataset();
        NeuralNetwork buildNetwork();
};
