#pragma once

#include <cstddef>
#include <vector>
#include "../network/NeuralNetwork.h"
#include "../types/Vector.h"

class AdamOptimizer {
    public:
        explicit AdamOptimizer(NeuralNetwork& network);

        void step(Scalar learning_rate, std::size_t batch_size);

    private:
        struct Moments {
            Vector _first;
            Vector _second;
        };

        NeuralNetwork& _network;
        std::vector<Moments> _moments;
        std::size_t _step_count {};
};
