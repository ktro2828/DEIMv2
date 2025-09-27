"""
DEIMv2: Real-Time Object Detection Meets DINOv3
Copyright (c) 2025 The DEIMv2 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))

import torch
import torch.nn as nn

from engine.core import YAMLConfig


def main(args):
    """main"""
    cfg = YAMLConfig(args.config, resume=args.resume)

    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        if "ema" in checkpoint:
            state = checkpoint["ema"]["module"]
        else:
            state = checkpoint["model"]

        # NOTE load train mode state -> convert to deploy mode
        cfg.model.load_state_dict(state)

    else:
        # raise AttributeError('Only support resume to load model.state_dict by now.')
        print("not load model.state_dict, use default init state dict...")

    class Model(nn.Module):
        def __init__(self, img_size: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("img_size", img_size)
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images):
            outputs = self.model(images)
            labels, boxes, scores = self.postprocessor(outputs, self.img_size)
            boxes = torch.cat([boxes, scores.unsqueeze(-1)], dim=-1)
            return boxes, labels

    img_size = cfg.yaml_cfg["eval_spatial_size"]
    data = torch.rand(args.batch_size, 3, *img_size)
    size = torch.tensor([img_size])
    model = Model(size)

    if args.dynamic:
        dynamic_axes = {"input": {0: "N"}}
    else:
        dynamic_axes = None

    output_file = args.resume.replace(".pth", ".onnx") if args.resume else "model.onnx"

    torch.onnx.export(
        model,
        data,
        output_file,
        input_names=["input"],
        output_names=["boxes", "labels"],
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        verbose=False,
        do_constant_folding=True,
    )

    if args.check:
        import onnx

        onnx_model = onnx.load(output_file)
        onnx.checker.check_model(onnx_model)
        print("Check export onnx model done...")

    if args.simplify:
        import onnx
        import onnxsim

        # input_shapes = {'images': [1, 3, 640, 640], 'orig_target_sizes': [1, 2]} if dynamic else None
        input_shapes = (
            {"images": data.shape, "orig_target_sizes": size.shape}
            if args.dynamic
            else None
        )
        onnx_model_simplify, check = onnxsim.simplify(
            output_file, test_input_shapes=input_shapes
        )
        onnx.save(onnx_model_simplify, output_file)
        print(f"Simplify onnx model {check}...")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str)
    parser.add_argument("--resume", "-r", type=str, required=True)
    parser.add_argument("-b", "--batch_size", type=int, default=1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--check", action="store_true", default=True)
    parser.add_argument("--simplify", action="store_true", default=False)
    parser.add_argument("--dynamic", action="store_true", default=False)
    args = parser.parse_args()
    main(args)
