#pragma once

#include "../types/ActivationType.h"
#include "../types/Vector.h"

Scalar activate(ActivationType type, Scalar weighted_sum);
Scalar activationDerivative(ActivationType type, Scalar weighted_sum);
