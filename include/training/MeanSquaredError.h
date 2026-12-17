#pragma once

#include "../types/Vector.h"

Scalar meanSquaredError(const Vector& prediction, const Vector& target);
Vector meanSquaredErrorGradient(const Vector& prediction, const Vector& target);
