#pragma once

#include <cstddef>
#include <format>
#include <stdexcept>
#include <string>

class TrainingException : public std::runtime_error {
    public:
        explicit TrainingException(const std::string& error_message)
        : std::runtime_error(error_message) {}
};

class EmptyDatasetException : public TrainingException {
    public:
        explicit EmptyDatasetException()
        : TrainingException("Dataset has no samples.") {}
};

class InvalidSettingsException : public TrainingException {
    public:
        explicit InvalidSettingsException(const std::string& reason)
        : TrainingException("Invalid settings. Reason: " + reason) {}
};

class InvalidDomainException : public TrainingException {
    public:
        explicit InvalidDomainException(const std::string& reason)
        : TrainingException("Invalid domain. Reason: " + reason) {}
};

class UndefinedTargetException : public TrainingException {
    public:
        explicit UndefinedTargetException()
        : TrainingException("Target function is not finite everywhere on its domain.") {}
};

class NotTrainedException : public TrainingException {
    public:
        explicit NotTrainedException()
        : TrainingException("Network must be trained before it is used.") {}
};

class SequenceTooShortException : public TrainingException {
    public:
        explicit SequenceTooShortException(std::size_t required, std::size_t received)
        : TrainingException(std::format("Sequence is too short. Required: {}, received: {}", required, received)) {}
};

class InvalidSequenceException : public TrainingException {
    public:
        explicit InvalidSequenceException()
        : TrainingException("Sequence contains a number that is not finite.") {}
};
