#pragma once

#include <functional>
#include "Vector.h"

using TargetFunction = std::function<Vector(const Vector&)>;
