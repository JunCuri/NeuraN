#pragma once

#include <cstddef>
#include <random>
#include <vector>
#include "Layer.h"
#include "ParameterBlock.h"
#include "../types/ActivationType.h"
#include "../types/NeuronCount.h"
#include "../types/Vector.h"

class NeuralNetwork {
    public:
        explicit NeuralNetwork(NeuronCount input_size)
        : _input_size(input_size)
        {}

        void addLayer(NeuronCount neuron_count, ActivationType activation, std::mt19937& generator);

        Vector predict(const Vector& input) const;

        Vector forward(const Vector& input);
        void backward(const Vector& loss_gradient);

        void resetGradients();

        std::vector<ParameterBlock*> getParameterBlocks();

        NeuronCount getInputSize() const;
        NeuronCount getOutputSize() const;

        std::size_t layerCount() const;

    private:
        NeuronCount _input_size;
        std::vector<Layer> _layers;
};
