#include "../../include/network/NeuralNetwork.h"
#include "../../include/exceptions/NetworkException.h"

void NeuralNetwork::addLayer(NeuronCount neuron_count, ActivationType activation, std::mt19937& generator) {
    _layers.push_back(Layer { getOutputSize(), neuron_count, activation, generator });
}

Vector NeuralNetwork::predict(const Vector& input) const {
    if (_layers.empty())
        throw EmptyNetworkException();

    Vector signal = input;

    for (const auto& layer : _layers)
        signal = layer.evaluate(signal);

    return signal;
}

Vector NeuralNetwork::forward(const Vector& input) {
    if (_layers.empty())
        throw EmptyNetworkException();

    Vector signal = input;

    for (auto& layer : _layers)
        signal = layer.forward(signal);

    return signal;
}

void NeuralNetwork::backward(const Vector& loss_gradient) {
    if (_layers.empty())
        throw EmptyNetworkException();

    Vector gradient = loss_gradient;

    for (auto layer_it = _layers.rbegin(); layer_it != _layers.rend(); ++layer_it)
        gradient = layer_it->backward(gradient);
}

void NeuralNetwork::resetGradients() {
    for (auto& layer : _layers)
        layer.resetGradients();
}

std::vector<ParameterBlock*> NeuralNetwork::getParameterBlocks() {
    std::vector<ParameterBlock*> blocks;

    for (auto& layer : _layers) {
        blocks.push_back(&layer.getWeights());
        blocks.push_back(&layer.getBiases());
    }

    return blocks;
}

NeuronCount NeuralNetwork::getInputSize() const {
    return _input_size;
}

NeuronCount NeuralNetwork::getOutputSize() const {
    return _layers.empty() ? _input_size : _layers.back().getOutputSize();
}

std::size_t NeuralNetwork::layerCount() const {
    return _layers.size();
}
