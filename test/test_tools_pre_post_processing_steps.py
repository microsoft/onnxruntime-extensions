# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import unittest

import numpy as np
import onnx
import onnxruntime as ort

from onnxruntime_extensions.tools.pre_post_processing import LetterBox, PrePostProcessor


class TestLetterBox(unittest.TestCase):
    def test_integer_and_rectangular_target_shapes(self):
        image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)

        for opset in (16, 18):
            for layout in ("HWC", "CHW"):
                for target_shape, width in ((5, 5), ((5, 6), 6)):
                    with self.subTest(opset=opset, layout=layout, target_shape=target_shape):
                        expected = np.pad(image, ((1, 2), (1, width - 4), (0, 0)), constant_values=42)
                        data = image
                        if layout == "CHW":
                            data = image.transpose(2, 0, 1)
                            expected = expected.transpose(2, 0, 1)

                        tensor_type = onnx.TensorProto.UINT8
                        helper = onnx.helper
                        model = helper.make_model(
                            helper.make_graph(
                                [helper.make_node("Identity", ["x"], ["y"])],
                                "identity",
                                [helper.make_tensor_value_info("x", tensor_type, expected.shape)],
                                [helper.make_tensor_value_info("y", tensor_type, expected.shape)],
                            ),
                            opset_imports=[helper.make_opsetid("", opset)],
                        )
                        inputs = [helper.make_tensor_value_info("image", tensor_type, data.shape)]
                        processor = PrePostProcessor(inputs, onnx_opset=opset)
                        processor.add_pre_processing([LetterBox(target_shape, fill_value=42, layout=layout)])
                        converted = processor.run(model)
                        session = ort.InferenceSession(
                            converted.SerializeToString(), providers=["CPUExecutionProvider"]
                        )
                        (actual,) = session.run(None, {"image": data})
                        np.testing.assert_array_equal(actual, expected)
