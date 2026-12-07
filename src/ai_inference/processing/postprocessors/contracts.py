def image_dimensions(config, *, nhwc=False):
    spec = config.inputs[0]
    if len(spec.shape) != 4:
        raise ValueError("model image input must have rank 4")
    dimensions = spec.shape[1:3] if nhwc else spec.shape[2:]
    if any(d is None for d in dimensions):
        raise ValueError("built-in model decoding requires concrete image dimensions")
    return dimensions


def checked_outputs(config, expected, *, allow_dynamic=False):
    actual = {s.name: s for s in config.outputs}
    if set(actual) != set(expected):
        raise ValueError("model output tensor names differ from decoder contract")
    for name, (dtype, shape) in expected.items():
        spec = actual[name]
        actual_shape = spec.shape[1:]
        shape_matches = actual_shape == shape
        if allow_dynamic:
            shape_matches = len(actual_shape) == len(shape) and all(
                got is None or want is None or got == want for got, want in zip(actual_shape, shape)
            )
        if spec.dtype != dtype or not shape_matches:
            raise ValueError(f"model output dtype/shape mismatch: {name}")
