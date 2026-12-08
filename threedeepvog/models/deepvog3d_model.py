import os
import torch
from ..models.segmentation_model import Unet_3in4out_model, SegResNet_3in3out_model, SegFormerB0_3in3out
import torch
import monai
from monai.transforms import (
    EnsureChannelFirst,   
    AsChannelLast,
    CastToType,
    Compose,
    Lambda,
    Resize,
    ScaleIntensity,
    ToTensor,   # Converts NumPy arrays to PyTorch tensors
)
from monai.transforms.compose import Transform

_NET_HW = (240, 320)   # the networks always run at this size (input is area-resized to it)


class Gray2Rgb(Transform):
    """
    Converts a gray image (a single color channel) to RGB (three color channels, identical to channel 0)
    and ensures the output is in the format (B, C, H, W).
    """
    def __call__(self, img: torch.Tensor) -> torch.Tensor:

        if img.ndim == 3:  # If (B, H, W), add a channel dimension
            img = img.unsqueeze(-1)  # Shape: (B, H, W, 1)
        if img.ndim == 4 and img.shape[-1] == 1:  # If batch of single-channel images
            img = img.repeat(1, 1, 1, 3)  # Repeat the channel to get RGB
        elif img.ndim == 4 and img.shape[-1] == 3:  # If shape is already (B, H, W, 3)
            pass  # No action needed
        else:
            raise ValueError(f'Input img to Gray2Rgb needs to have 1 or 3 channels, got {img.shape[-1]}.')
        # Ensure the image has channels first: (B, C, H, W)
        return img


class Model_3DeepVOG:
    """
    Wrapper class for eye-feature segmentation models used in 3DeepVOG.

    This class:
    - builds the selected segmentation network (SegResNet / UNet / SegFormer)
    - loads pretrained weights
    - moves the model to the correct device
    - defines preprocessing and postprocessing transforms
    - provides a unified `predict()` interface

    The model operates on grayscale video frames resized to a fixed
    processing resolution (default: 240x320).
    """
    
    def __init__(self, device="cpu",
                 model=None,
                 ff_model_weights=None,
                 video_width=320,
                 video_height=240,
                 fast_inference=True,
                 inference_precision="fp32"):

        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        # fast_inference: plain-tensor pre/post-processing (no MONAI MetaTensor tracking, 2-D instead of 3-D
        #   area resizes), same maths as the MONAI transform chain below (False = original path).
        # inference_precision: "fp32" (default) = same arithmetic as the original path; "fp16" = autocast on CUDA
        #   for SegResNet (network ~2x faster, but ~0.01 % of mask pixels move, which shifts the iris ellipse by
        #   up to ~1 px and the torsion with it; ~15 % faster end to end). SegFormer / UNet always run fp32.
        self.fast_inference = bool(fast_inference)
        self.use_fp16 = (str(inference_precision).lower() == "fp16") and self.device.type == "cuda" \
            and model in (None, "SegResNet_3in3out")
        self._channels_last = self.fast_inference and self.device.type == "cuda" and model in (None, "SegResNet_3in3out")
        base_dir = os.path.dirname(__file__)
        # ---- build model instance ----
        if model is None:
            model = SegResNet_3in3out_model()
        else:
            if model == "Unet_3in4out":
                model = Unet_3in4out_model()
            elif model == "SegResNet_3in3out":
                model = SegResNet_3in3out_model()
                ff_model_weights = os.path.join(base_dir, "SegResNet_weights.pth")
            elif model == "SegFormerB0_3in3out":
                model = SegFormerB0_3in3out()
                ff_model_weights = os.path.join(base_dir, "SegFormer_weights.pth")
            else:
                raise ValueError(f"Unsupported model type: {model}")

        state_dict = torch.load(ff_model_weights, map_location="cpu")  # safest
        model.load_state_dict(state_dict)

        # ---- IMPORTANT: move model to device AFTER loading ----
        model = model.to(self.device).eval()

        # ---- keep references ----
        self.model = model
        self.video_width = video_width
        self.video_height = video_height
        
        # set up transformation pipeline: forward and inverse
        sigmoid = torch.nn.Sigmoid()
        video_shape = (video_height, video_width)
        # out_channel, in_channel = model.out_channels, model.in_channels
        
        transforms = Compose(
            [
                Gray2Rgb(),
                ScaleIntensity(),
                Resize(spatial_size=(240, 320, 3)),  # Ensure the spatial size matches the image dimensions
                CastToType(torch.float32),
                ToTensor(),
            ]
            )
        transforms_inv_seg = Compose(
                [
                    Lambda(lambda im: sigmoid(im)),
                    AsChannelLast(channel_dim=1),
                    Resize(spatial_size=(video_height, video_width, 3)) # Resize to match video_shape
                ]
            )

        self.video_shape = video_shape
        self.ff_model_weights = ff_model_weights
        if self._channels_last:
            model = model.to(memory_format=torch.channels_last)
        self.model = model
        self.device = self.device
        self.transforms = transforms
        self.transforms_inv_seg = transforms_inv_seg

    def get_model(self):
        '''
        Returns
        -------
        model: pytorch/monai 3D UNet/VNet model
            model can handled as any other torch.nn.Module

        '''
        return self.model
    
    def empty_gpu_cache(self):
        torch.cuda.empty_cache()
    
    def _predict_fast(self, x: torch.Tensor) -> torch.Tensor:
        """Same result as the MONAI path for (B,H,W) grayscale input: batch-global min-max scaling
        (MONAI ScaleIntensity), area resize to the network size, gray -> 3 identical channels, network,
        sigmoid, area resize back to the video size, channels last (B,H,W,3)."""
        with torch.no_grad():
            x = x.to(self.device, dtype=torch.float32)                    # (B,H,W)
            mn, mx = x.amin(), x.amax()
            rng = mx - mn
            # MONAI rescale_array: constant batch -> arr * minv (= 0)
            x = torch.where(rng > 0, (x - mn) / rng.clamp_min(1e-30), torch.zeros_like(x))
            x = x.unsqueeze(1)                                            # (B,1,H,W)
            if tuple(x.shape[-2:]) != _NET_HW:                            # MONAI Resize (240, 320, 3), mode "area"
                x = torch.nn.functional.interpolate(x, size=_NET_HW, mode="area")
            x3 = x.expand(-1, 3, -1, -1).contiguous(
                memory_format=torch.channels_last if self._channels_last else torch.contiguous_format)
            if self.use_fp16:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = self.model(x3)
            else:
                logits = self.model(x3)
            y = torch.sigmoid(logits.float())
            if tuple(y.shape[-2:]) != tuple(self.video_shape):            # MONAI Resize (video_h, video_w, 3)
                y = torch.nn.functional.interpolate(y, size=tuple(self.video_shape), mode="area")
            return y.permute(0, 2, 3, 1).contiguous()

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict segmentation maps for input images.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, H, W, C) for RGB images or (B, H, W) for grayscale images.

        Returns
        -------
        torch.Tensor
            Output tensor of shape (B, H, W, 4) with segmentation maps for:
            0. Pupil, 1. Iris, 2. Glints, 3. Visible map.
        """
        if self.fast_inference and x.ndim == 3:
            return self._predict_fast(x)
        with torch.no_grad():
            x_trans = self.transforms(x).permute(0, 3, 1, 2)  # Convert to (B, C, H, W)
            y = self.transforms_inv_seg(self.model(x_trans))  # Shape: (B, H, W, out_model)
        return y
