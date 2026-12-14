# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

import numpy as np
import torch



class imageSuperNet:
    """RealESRGAN x4, loaded with spandrel instead of realesrgan/basicsr (basicsr no longer builds from source on
    recent Python and breaks on recent torchvision). Same network and weights, and the same steps as
    RealESRGANer.enhance with tile=0, pre_pad=0 and half=True, including its BGR channel order."""

    def __init__(self, config) -> None:
        from spandrel import ModelLoader

        self.device = torch.device(config.device)
        self.model = ModelLoader().load_from_file(config.realesrgan_ckpt_path).model.eval().half()

    @torch.no_grad()
    def __call__(self, image, tile_size=0, check=lambda: None):
        img = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)))[None]
        out = upscale_tiles(self.model, x.to(self.device, torch.float16), tile_size, check)
        # Preserve release rounding. Keep pixels on the GPU through projection.
        return out[0].permute(1, 2, 0).flip(-1).float().clamp_(0, 1).mul_(255).round_().byte()


def upscale_tiles(model, image, tile_size, check, pad=32):
    """Crop a context halo from each x4 prediction. No padding at the true image edges."""
    h, w = image.shape[-2:]
    if not tile_size or tile_size >= max(h, w):
        return model(image)
    result = image.new_empty((*image.shape[:-2], 4*h, 4*w))
    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            check()
            top, left = max(y-pad, 0), max(x-pad, 0)
            end_y, end_x = min(y+tile_size, h), min(x+tile_size, w)
            patch = model(image[..., top:end_y+pad, left:end_x+pad])
            result[..., 4*y:4*end_y, 4*x:4*end_x] = patch[
                ..., 4*(y-top):4*(end_y-top), 4*(x-left):4*(end_x-left)
            ]
            del patch
    return result
