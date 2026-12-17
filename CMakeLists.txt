cmake_minimum_required(VERSION 3.20)

project(neuralnet LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(
    neuralnet_core
    STATIC
    src/approximation/Domain.cpp
    src/approximation/FunctionApproximator.cpp
    src/approximation/Normalizer.cpp
    src/network/Activation.cpp
    src/network/Layer.cpp
    src/network/NeuralNetwork.cpp
    src/patterns/PatternGenerator.cpp
    src/patterns/PatternPredictor.cpp
    src/training/AdamOptimizer.cpp
    src/training/Dataset.cpp
    src/training/MeanSquaredError.cpp
    src/training/Trainer.cpp
)

add_executable(neuralnet src/main.cpp)
target_link_libraries(neuralnet PRIVATE neuralnet_core)

option(NEURALNET_BUILD_TESTS "Build the neuralnet tests" ON)

if(NEURALNET_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
