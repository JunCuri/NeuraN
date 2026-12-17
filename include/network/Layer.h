#pragma once

#include <cstddef>
#include <random>
#include "ParameterBlock.h"
#include "../types/ActivationType.h"
#include "../types/NeuronCount.h"
#include "../types/Vector.h"

class Layer {
    public:
        Layer(NeuronCount input_size, NeuronCount output_size, ActivationType activation, std::mt19937& generator);

        Vector evaluate(const Vector& input) const;

        Vector forward(const Vector& input);
        Vector backward(const Vector& output_gradient);

        void resetGradients();

        ParameterBlock& getWeights();
        ParameterBlock& getBiases();

        NeuronCount getInputSize() const;
        NeuronCount getOutputSize() const;

    private:
        NeuronCount _input_size;
        NeuronCount _output_size;
        ActivationType _activation;

        ParameterBlock _weights;
        ParameterBlock _biases;

        Vector _last_input;
        Vector _last_weighted_sums;

        void initializeParameters(std::mt19937& generator);

        std::size_t weightIndex(NeuronCount neuron, NeuronCount input) const;
        Vector computeWeightedSums(const Vector& input) const;
        Vector applyActivation(const Vector& weighted_sums) const;
};
