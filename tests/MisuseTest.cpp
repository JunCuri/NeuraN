#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include "../include/approximation/FunctionApproximator.h"
#include "../include/exceptions/NetworkException.h"
#include "../include/exceptions/TrainingException.h"
#include "../include/patterns/PatternPredictor.h"

namespace {

template <typename ExpectedException, typename Action>
bool throws(const std::string& name, Action action) {
    try {
        action();
    }

    catch (const ExpectedException& e) {
        std::cout << "PASS | " << name << " | " << e.what() << "\n";
        return true;
    }

    catch (const std::exception& e) {
        std::cout << "FAIL | " << name << " | Wrong exception: " << e.what() << "\n";
        return false;
    }

    std::cout << "FAIL | " << name << " | Nothing was thrown\n";
    return false;
}

}

int main() {
    std::mt19937 generator(1);
    const TargetFunction identity = [](const Vector& in) { return in; };
    const Domain unit { { 0 }, { 1 } };

    bool passed { true };

    passed &= throws<EmptyNetworkException>("empty network", [&] {
        NeuralNetwork(1).predict({ 1 });
    });

    passed &= throws<EmptyLayerException>("empty layer", [&] {
        NeuralNetwork(1).addLayer(0, ActivationType::TANH, generator);
    });

    passed &= throws<SizeMismatchException>("wrong input size", [&] {
        NeuralNetwork network(2);
        network.addLayer(1, ActivationType::TANH, generator);
        network.predict({ 1 });
    });

    passed &= throws<InvalidDomainException>("reversed bounds", [&] {
        Domain { { 1 }, { 0 } };
    });

    passed &= throws<NotTrainedException>("not trained", [&] {
        FunctionApproximator(identity, unit).evaluate({ 0.5 });
    });

    passed &= throws<UndefinedTargetException>("undefined target", [&] {
        FunctionApproximator([](const Vector& in) { return Vector { std::log(in[0] - 1) }; }, unit).train();
    });

    passed &= throws<EmptyDatasetException>("no samples", [&] {
        FunctionApproximator(identity, unit, ApproximatorSettings { ._sample_count = 0 }).train();
    });

    passed &= throws<InvalidSettingsException>("zero batch size", [&] {
        Trainer(TrainingSettings { ._batch_size = 0 });
    });

    passed &= throws<NotTrainedException>("predictor not trained", [&] {
        PatternPredictor().guessNext({ 1, 2, 3, 4, 5, 6 });
    });

    PatternPredictor predictor(PredictorSettings { ._sample_count = 10, ._training = { ._epochs = 1 } });
    predictor.train();

    passed &= throws<SequenceTooShortException>("short sequence", [&] {
        predictor.guessNext({ 1, 2, 3 });
    });

    passed &= throws<InvalidSequenceException>("infinite number", [&] {
        predictor.guessNext({ 1, 2, 3, 4, 5, std::numeric_limits<Scalar>::infinity() });
    });

    passed &= throws<InvalidSettingsException>("window of one number", [&] {
        PatternPredictor(PredictorSettings { ._window_size = 1 });
    });

    return passed ? 0 : 1;
}
