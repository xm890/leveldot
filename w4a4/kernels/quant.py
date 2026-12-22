"""FP32 scalar conversion shared with the original quantizer."""

import numpy as np


def scalar_reciprocal(v):
    return float(np.float32(1.0) / np.float32(v))
