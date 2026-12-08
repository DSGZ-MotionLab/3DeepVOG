"""
3DeepVOG CLI Tool - Eye Tracking Pipeline Configuration (under development)

This script is part of the 3DeepVOG project. It parses command-line arguments and sets up
configuration parameters for processing eye-tracking videos, including gaze estimation,
torsion tracking, and segmentation.

Author: Jingkang Zhao
Date: 19-01-2026
Version: 2.1.0
"""

from pprint import pprint
import argparse
import os, platform, torch, sys
from .utils.read_and_save import get_video_info_torch


def get_conf_args(active_args: dict) -> dict:
    """
    Given user arguments, extract video metadata and construct a dictionary of config parameters.

    Returns:
        dict: Configuration with video info, derived paths, and default values.
    """
    # --- Setup ---
    device = torch.device("mps") if torch.backends.mps.is_available() \
        else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    
    if active_args['mode'] == 'predict':
        input_vid = active_args['pred_vid']
    else:
        input_vid = active_args['fit_vid']

    OS_name = 'macOS' if platform.system() == 'Darwin' else platform.system()

    # --- Video Input ---
    vid_root, vid_name = os.path.split(input_vid)
    vid_base_name, vid_ext = os.path.splitext(vid_name)

    # self.out_dir = active_args['save_folder']
    log_dir = active_args.get('log_dir', os.path.join(vid_root, 'log'))
    save_folder = os.path.join(log_dir, f"{active_args['mode']}")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_folder, exist_ok=True)

    if active_args['eyeball_path'] is None:
        default_eyeball_folder = os.path.join(log_dir, "fit")
        save_path = os.path.join(default_eyeball_folder, f"model_params.json")
        active_args['eyeball_path'] = save_path
    else:
        if not os.path.exists(active_args['eyeball_path']):
            print(f"Error: Eyeball parameter file does not exist :(")
            sys.exit(1)  # Exit the script with error code 1

    vid_info = get_video_info_torch(input_vid)
    vid_name_root, ext, vid_reader, \
    (vid_nr_frames, vid_h, vid_w, vid_channels), \
        vid_shape_src, vid_img_scaling_factor, vid_fps = vid_info

    # --- Param Defaults ---
    conf_args = {
        'OS': OS_name,
        'vid_h_origin': vid_h,
        'vid_w_origin': vid_w,
        'vid_name_root': vid_name_root,
        'vid_reader': vid_reader,
        'resolution': (vid_w, vid_h),
        'vid_channels': vid_channels,
        'vid_fps': vid_fps,
        'vid_timestep': 1 / vid_fps,
        'vid_nr_frames': vid_nr_frames,
        'vid_img_scaling_factor': vid_img_scaling_factor,
        'input_vid': input_vid,
        'vid_root': vid_root,
        'vid_name': vid_name,
        'vid_base_name': vid_base_name,
        'vid_ext': vid_ext,
        'early_stop': False,
        'max_frame': active_args.get('max_frame', vid_nr_frames),  # None means all frames by default
        'log_dir': log_dir,
        'save_folder': save_folder,

    }
    # default_eyeball_path = os.path.join(conf_args['vid_root'], 
    #                         f"{conf_args['vid_base_name']}_{active_args['eyeball_model']}_eyeball_model.json")
    # conf_args['eyeball_path'] = active_args.get('eyeball_path', default_eyeball_path)
    return conf_args


def make_args():
    is_ipython = 'ipykernel' in sys.modules
    if is_ipython:
        return {
            # --- Required / Core Inputs ---
            # 'pred_vid': None,
            # 'fit_vid': None,
            'mode': "auto",
            # --- Runtime / Device ---
            'is_parallel': "False",
            'device': "cpu",

            # --- Segmentation ---
            'segmentation_model': None,
            'segmentation_model_weights_path': None,

            # --- Gaze & Eyeball ---
            'write_seg_video_type': 'processed',  # 'raw', 'processed', False
            'gaze_tracking_flag': False,
            'eyeball_model': "PL",
            'model_frozen': True,   #only for PL

            # --- Torsion ---
            'torsion_tracking_flag': False,
            'torsion_collecte_detail': False,
            'torsion_geometric_correction_type': "polish_2D",
            'torsion_angular_pxl2deg': 0.1,
            'torsion_radial_pxl': 60,
            'torsion_n_subimgs': 100,
            'torsion_max_deg': 15.0,
            'torsion_subimg_angular_deg': 90.0,
            'torsion_subimg_h_pxl': 15,
            'torsion_coverage_rate_threshold': 0.7,
            'torsion_force_update_template_interval_sec': 5.0,
            'torsion_TM_algorithm': "stochastic",

            # --- Visualization ---
            # 'viz_results': False,
            'viz_frame_interval': 1,
            'alpha_seg_overlay': 0.3,
            'viz_time_range': 5.0,
            'seg_video_flag': False,
            'seg_overlay_alpha': 0.35,
            'fit_video_flag': False,

            # --- Processing Options ---
            'connected_components': True,
            'fit_iris_ellipse': True,
            'max_eyeball_param_opt_iters': 10000,
            'batch_size': 32,

            # --- Thresholds ---
            'th_under_exposure': 0.1,
            'th_over_exposure': 0.9,
            'threshold_pupil': 0.5,
            'threshold_iris': 0.5,
            'threshold_glints': 0.5,
            'threshold_sclera': 0.5,
            'threshold_confidence_pupil': 0.985,
            'threshold_confidence_iris': 0.985,
            'blink_threshold': 0.735,
            'blink_baseline_s': 3.0,     # open-eye iris level = running median over this many seconds
            'blink_min_depth': 0.08,     # a blink hides at least this fraction of the iris ...
            'blink_depth_sigma': 6.0,    # ... and at least this many times the signal's frame-to-frame noise
            'blink_gap_ms': 60.0,        # merge dips separated by <= this
            'blink_min_ms': 80.0,        # a dip shorter than this is segmentation flicker, not a blink
            'blink_max_ms': 1000.0,      # a closure longer than this is lost tracking, not a blink
            'blink_lid_max': 0.97,       # ... and only when the lid covers the pupil: pupil fraction inside the eye opening < this
            'blink_complete': 0.5,       # a blink is 'complete' when it hides at least this fraction of the iris

            # --- Speed ---
            'fast_inference': True,          # plain-tensor pre/post-processing around the network (same result)
            'inference_precision': "fp32",   # "fp16": network ~2x faster, but iris ellipses move up to ~1 px
            'prefetch_batches': 4,           # video reader thread decodes this many batches ahead

            # --- Camera Parameters ---
            'focal_length': 16.0,
            'focal_length_pxl': None,
            'sensor_size': [4.8, 3.6]
        }
    
    
    else:
        parser = argparse.ArgumentParser(description="Eye Tracking Pipeline Configuration")
        parser.add_argument('--version', action='version', version='DeepVOG CLI 1.0.0')

        # --- Required / Core Inputs ---
        parser.add_argument('--pred_vid', type=str, default="xxx",
                            help="Path to the video used for prediction")

        parser.add_argument('--fit_vid', type=str, default=argparse.SUPPRESS,
                            help="Path to the video used for eyeball fitting; defaults to pred_vid if not provided")

        parser.add_argument('--mode', type=str, choices=["fit", "predict", "auto"], default="auto",
                            help="'fit', 'predict', or 'auto' to choose processing mode")

        # --- Runtime / Device ---
        parser.add_argument('--is_parallel', type=str, default="False",
                            help="Enable parallel (multi-threaded) processing")
        parser.add_argument('--device', type=str, choices=["cpu", "cuda", "mps"], default="cpu",
                            help="Compute device to use: 'cpu', 'cuda', or 'mps'")

        # --- Segmentation ---
        parser.add_argument('--segmentation_model', type=str,
                            help="Name of the segmentation model to use (e.g., 'SegResNet_3in3out')")

        parser.add_argument('--segmentation_model_weights_path', type=str,
                            help="Path to pre-trained segmentation model weights")

        # --- Gaze & Eyeball ---
        parser.add_argument('--write_seg_video_type', type=str, default= False,
                            help="Which segmentation maps to extract: 'raw', 'processed', or False")

        parser.add_argument('--gaze_tracking_flag', action='store_true',
                            help="Enable gaze tracking")

        parser.add_argument('--eyeball_model', type=str, default="PL", choices=["simple", "LeGrand", "PL"],
                            help="Eyeball model type: 'simple', 'LeGrand', or 'PL'")
        
        parser.add_argument('--model_frozen', action='store_true', default=True,
                            help="Freeze the eyeball model parameters (only for PL model)")

        parser.add_argument('--eyeball_path', type=str, default=argparse.SUPPRESS,
                            help="Path to custom eyeball model JSON file")

        # --- Torsion ---
        parser.add_argument('--do_torsion_tracking', action='store_true',
                            help="Enable torsion tracking")

        parser.add_argument('--torsion_collecte_detail', action='store_true',
                            help="Enable detailed torsion info collection")

        parser.add_argument('--torsion_geometric_correction_type', type=str, default="polish_2D",
                            help="Geometric correction type: '2D', 'polish_2D', or '3D'")

        parser.add_argument('--torsion_angular_pxl2deg', type=float, default=0.1,
                            help="Angular pixel-to-degree conversion factor (deg/pxl)")

        parser.add_argument('--torsion_radial_pxl', type=int, default=60,
                            help="Number of radial pixels used for torsion analysis")

        parser.add_argument('--torsion_n_subimgs', type=int, default=100,
                            help="Number of subimages used for stochastic torsion method")

        parser.add_argument('--torsion_max_deg', type=float, default=15.0,
                            help="Maximum torsional rotation in degrees")

        parser.add_argument('--torsion_subimg_angular_deg', type=float, default=90.0,
                            help="Angular size of each subimage window (deg)")

        parser.add_argument('--torsion_subimg_h_pxl', type=int, default=15,
                            help="Subimage height in pixels")

        parser.add_argument('--torsion_coverage_rate_threshold', type=float, default=0.7,
                            help="Threshold for subimage coverage acceptance")

        parser.add_argument('--torsion_force_update_template_interval_sec', type=float, default=5.0,
                            help="Force-update interval for torsion template (not currently used)")

        parser.add_argument('--torsion_TM_algorithm', type=str, choices=["stochastic", "subimage"], default="stochastic",
                            help="Torsion tracking algorithm: 'stochastic' or 'subimage'")

        # --- Visualization ---
        # parser.add_argument('--viz_segmentation', action='store_true',
        #                     help="Visualize segmentation overlay")

        parser.add_argument('--viz_gaze', action='store_true',
                            help="Visualize gaze vector and target")

        parser.add_argument('--viz_torsion', action='store_true',
                            help="Visualize torsion overlays")

        parser.add_argument('--viz_frame_interval', type=int, default=1,
                            help="Frame interval for visualization (e.g., 1 = every frame)")

        parser.add_argument('--alpha_seg_overlay', type=float, default=0.3,
                            
                            help="Alpha transparency for segmentation overlay")
        parser.add_argument('--viz_time_range', type=float, default=5.0,
                            help="Time range (in seconds) for visualization buffer")

        # --- Processing Options ---
        parser.add_argument('--connected_components', action='store_true', default=True,
                            help="Enable connected components filtering in segmentation")

        parser.add_argument('--fit_iris_ellipse', action='store_true', default=True,
                            help="Fit an ellipse to the iris region")

        parser.add_argument('--max_eyeball_param_opt_iters', type=int, default=10000,
                            help="Maximum iterations for eyeball parameter optimization")

        parser.add_argument('--max_frame', type=int, default=argparse.SUPPRESS,
                            help="Maximum number of frames to process (default: all)")

        parser.add_argument('--batch_size', type=int, default=32,
                            help="Batch size for processing frames")

        # --- Thresholds ---
        parser.add_argument('--th_under_exposure', type=float, default=0.1,
                            help="Threshold for underexposed frame filtering")

        parser.add_argument('--th_over_exposure', type=float, default=0.9,
                            help="Threshold for overexposed frame filtering")

        parser.add_argument('--threshold_pupil', type=float, default=0.5,
                            help="Threshold for pupil segmentation")

        parser.add_argument('--threshold_iris', type=float, default=0.5,
                            help="Threshold for iris segmentation")

        parser.add_argument('--threshold_glints', type=float, default=0.5,
                            help="Threshold for glint segmentation")

        parser.add_argument('--threshold_sclera', type=float, default=0.5,
                            help="Threshold for sclera segmentation")

        parser.add_argument('--threshold_confidence_pupil', type=float, default=0.985,
                            help="Confidence threshold for valid pupil detection")

        parser.add_argument('--threshold_confidence_iris', type=float, default=0.985,
                            help="Confidence threshold for valid iris detection")

        parser.add_argument('--blink_threshold', type=float, default=0.735,
                            help="Threshold of the per-frame lid-overlap flag (pupil mask inside the sclera mask)")
        parser.add_argument('--blink_baseline_s', type=float, default=3.0,
                            help="Blink events: open-eye iris level = running median over this many seconds")
        parser.add_argument('--blink_min_depth', type=float, default=0.08,
                            help="Blink events: a blink hides at least this fraction of the iris")
        parser.add_argument('--blink_depth_sigma', type=float, default=6.0,
                            help="Blink events: ... and at least this many times the signal's frame-to-frame noise")
        parser.add_argument('--blink_gap_ms', type=float, default=60.0,
                            help="Blink events: merge dips separated by at most this many ms")
        parser.add_argument('--blink_min_ms', type=float, default=80.0,
                            help="Blink events: a dip shorter than this is segmentation flicker, not a blink")
        parser.add_argument('--blink_max_ms', type=float, default=1000.0,
                            help="Blink events: a closure longer than this is lost tracking, not a blink")
        parser.add_argument('--blink_lid_max', type=float, default=0.97,
                            help="Blink events: the lid must cover the pupil, i.e. pupil fraction inside the eye opening below this")
        parser.add_argument('--blink_complete', type=float, default=0.5,
                            help="Blink events: 'complete' when the deepest point hides at least this fraction of the iris")
        parser.add_argument('--inference_precision', type=str, choices=["fp32", "fp16"], default="fp32",
                            help="Segmentation network precision on CUDA (fp16: ~2x faster network, iris ellipses move up to ~1 px)")
        parser.add_argument('--prefetch_batches', type=int, default=4,
                            help="Number of batches the video reader thread decodes ahead")

        # --- Camera Parameters ---
        parser.add_argument('--focal_length', type=float, default=16.0,
                            help="Camera focal length in mm")

        parser.add_argument('--focal_length_pxl', type=float, default=None,
                            help="Optional: focal length in pixels (overrides mm if provided)")

        parser.add_argument('--sensor_size', type=float, nargs=2, default=[4.8, 3.6],
                            help="Senso}r size (width height) in mm")
        
        return vars(parser.parse_args())


def main():
    args = make_args()
    # pred_vid = args['pred_vid']
    pred_vid = pred_vid = '/Users/jzhao/Desktop/Doctoral_project/DeepVOG/video_test/ES_gaze.mp4'
    args['fit_vid'] = args.get('fit_vid', pred_vid)
    if args['mode'] == 'auto':
        args['mode'] = 'fit'  # or infer intelligently later

    conf_args = get_conf_args(args)
    active_args = {**args, **conf_args}
    pprint(active_args)

if __name__ == "__main__":
    main()