#pragma once

#include <cstddef>
#include <format>
#include <stdexcept>
#include <string>

class NetworkException : public std::runtime_error {
    public:
        explicit NetworkException(const std::string& error_message)
        : std::runtime_error(error_message) {}
};

class EmptyNetworkException : public NetworkException {
    public:
        explicit EmptyNetworkException()
        : NetworkException("Network has no layers.") {}
};

class EmptyLayerException : public NetworkException {
    public:
        explicit EmptyLayerException()
        : NetworkException("A layer needs at least one input and one neuron.") {}
};

class SizeMismatchException : public NetworkException {
    public:
        explicit SizeMismatchException(std::size_t expected, std::size_t received)
        : NetworkException(std::format("Size mismatch. Expected: {}, received: {}", expected, received)) {}
};
