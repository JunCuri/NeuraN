# Neuralnet

A neural network written from scratch in C++20 that learns to approximate functions and to guess the next number of a pattern. No dependencies outside the standard library.

## Build and run

```sh
cmake -S . -B build
cmake --build build --parallel 2
./build/neuralnet sine
ctest --test-dir build --output-on-failure
```

Running `./build/neuralnet` without arguments lists the available functions.

## Guess a pattern

```sh
./build/neuralnet pattern 1 2 4 8 16 32
./build/neuralnet pattern
```

The first command guesses the next number. The second one shows a few well-known sequences and the error for each kind of pattern.

The network trains on random sequences of five kinds: arithmetic, geometric, quadratic, Fibonacci-like, and repeating cycles of 2 to 4 numbers. It is never told which kind it is looking at. It only sees the last 6 numbers, as steps divided by the largest step, so the size of the numbers does not matter.

The guess is an estimate, not a formula, so it gets less exact as the steps grow. Sequences that follow another rule, such as the primes, still get a guess. It may land close, but there is no reason to trust it. To teach it a new kind, add it to `PatternType` and `src/patterns/PatternGenerator.cpp`.

## Approximate your own function

Add an entry to `createExamples()` in `src/main.cpp`, or use the class directly:

```cpp
FunctionApproximator approximator(
    [](const Vector& in) { return Vector { std::exp(-in[0] * in[0]) }; },
    Domain { { -3 }, { 3 } }
);

approximator.train();
Vector result = approximator.evaluate({ 0.5 });
```

A function can have any number of inputs and outputs. The `Domain` takes one lower and one upper bound per input. Results outside the domain are meaningless, because the network never saw that region.

## Where to read first

1. `src/network/Layer.cpp`: the forward pass and backpropagation
2. `src/training/Trainer.cpp`: the training loop
3. `src/training/AdamOptimizer.cpp`: how gradients change the weights
4. `src/approximation/FunctionApproximator.cpp`: sampling, normalization, and putting it together
5. `src/patterns/PatternPredictor.cpp`: the same network, trained on sequences instead of a function
