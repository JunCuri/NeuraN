#include "../../include/network/Layer.h"

#include <algorithm>
#include <cmath>
#include "../../include/exceptions/NetworkException.h"
#include "../../include/network/Activation.h"

Layer::Layer(NeuronCount input_size, NeuronCount output_size, ActivationType activation, std::mt19937& generator)
: _input_size(input_size)
, _output_size(output_size)
, _activation(activation)
, _weights(input_size * output_size)
, _biases(output_size)
{
    if (input_size == 0 || output_size == 0)
        throw EmptyLayerException();

    initializeParameters(generator);
}

Vector Layer::evaluate(const Vector& input) const {
    return applyActivation(computeWeightedSums(input));
}

Vector Layer::forward(const Vector& input) {
    _last_weighted_sums = computeWeightedSums(input);
    _last_input = input;

    return applyActivation(_last_weighted_sums);
}

Vector Layer::backward(const Vector& output_gradient) {
    if (output_gradient.size() != _last_weighted_sums.size())
        throw SizeMismatchException(_last_weighted_sums.size(), output_gradient.size());

    Vector input_gradient(_input_size);

    for (NeuronCount neuron = 0; neuron < _output_size; ++neuron) {
        auto sum_gradient = output_gradient[neuron]
            * activationDerivative(_activation, _last_weighted_sums[neuron]);

        for (NeuronCount input = 0; input < _input_size; ++input) {
            auto index = weightIndex(neuron, input);

            _weights._gradients[index] += sum_gradient * _last_input[input];
            input_gradient[input] += sum_gradient * _weights._values[index];
        }

        _biases._gradients[neuron] += sum_gradient;
    }

    return input_gradient;
}

void Layer::resetGradients() {
    std::ranges::fill(_weights._gradients, 0.0);
    std::ranges::fill(_biases._gradients, 0.0);
}

ParameterBlock& Layer::getWeights() {
    return _weights;
}

ParameterBlock& Layer::getBiases() {
    return _biases;
}

NeuronCount Layer::getInputSize() const {
    return _input_size;
}

NeuronCount Layer::getOutputSize() const {
    return _output_size;
}

void Layer::initializeParameters(std::mt19937& generator) {
    auto connections = _activation == ActivationType::RELU
        ? static_cast<Scalar>(_input_size)
        : static_cast<Scalar>(_input_size + _output_size);

    std::normal_distribution<Scalar> weight_distribution(0.0, std::sqrt(2.0 / connections));
    std::uniform_real_distribution<Scalar> bias_distribution(-1.0, 1.0);

    for (auto& weight : _weights._values)
        weight = weight_distribution(generator);

    for (auto& bias : _biases._values)
        bias = bias_distribution(generator);
}

std::size_t Layer::weightIndex(NeuronCount neuron, NeuronCount input) const {
    return neuron * _input_size + input;
}

Vector Layer::computeWeightedSums(const Vector& input) const {
    if (input.size() != _input_size)
        throw SizeMismatchException(_input_size, input.size());

    Vector weighted_sums(_output_size);

    for (NeuronCount neuron = 0; neuron < _output_size; ++neuron) {
        auto sum = _biases._values[neuron];

        for (NeuronCount i = 0; i < _input_size; ++i)
            sum += _weights._values[weightIndex(neuron, i)] * input[i];

        weighted_sums[neuron] = sum;
    }

    return weighted_sums;
}

Vector Layer::applyActivation(const Vector& weighted_sums) const {
    Vector output(weighted_sums.size());

    for (std::size_t i = 0; i < weighted_sums.size(); ++i)
        output[i] = activate(_activation, weighted_sums[i]);

    return output;
}
