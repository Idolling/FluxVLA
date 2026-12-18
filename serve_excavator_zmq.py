"""在 Thor 上起一个与 encode_predict_request 协议匹配的 ZMQ 推理服务。

为什么不用 scripts/zmq_inference_server.py：
  build_zmq_eval_server_from_config 注册的 _handle_predict(observation, ...)
  与 PolicyServer 的 msgpack 分发 `handler(**data)` 不匹配（请求里是 obs_data），
  会直接报 "got an unexpected keyword argument 'obs_data'"。
  zmq_server.create_server() 的 predict_action(obs_data, unnorm_key) 与
  encode_predict_request 是一对，且同样支持 dataset/denormalize/last_raw_state。

用法:
  python serve_excavator_zmq.py [--config ...] [--host 0.0.0.0] [--port 5555] [--device cuda:0]
"""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2

import torch
import torch.nn.functional as F
import torchvision
from mmengine import Config
from safetensors.torch import load_file

from fluxvla.engines import (build_dataset_from_cfg, build_transform_from_cfg,
                             build_vla_from_cfg)
from fluxvla.engines.runners.serving.zmq_server import create_server
from fluxvla.engines.utils.torch_utils import \
    configure_inference_attention_defaults
from fluxvla.engines.runners.serving import serializers as _serializers
from fisheye_image import Undistorter, crop_box_pixels

DEFAULT_CFG = ('configs/pi05/'
               'pi05_paligemma_electric_excavator_lora_finetune.py')


def _gpu_decode_image(data: bytes):
    """torchvision GPU 解码。

    CUDA 可用时返回 **GPU 上的 [3,H,W] RGB uint8 张量**（不搬回 CPU、不 permute）：
    _RemotePreprocessDataset 紧接着在 GPU 上做翻转/去畸变/裁剪，直接吃这个张量，
    省掉 D2H→H2D 往返，最终只把裁剪后的小图搬回 CPU。
    非 CUDA 环境回退到 CPU cv2 解码（返回 [H,W,3] BGR，与旧行为一致）。
    """
    if not torch.cuda.is_available():
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    buf = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    return torchvision.io.decode_jpeg(buf, device="cuda")     # [3,H,W] RGB uint8 (GPU)


_serializers.decode_image = _gpu_decode_image


class _RemotePreprocessDataset:
    """服务端补上原来在客户端做的 翻转 + 去畸变 + 裁剪（head、side）。

    三件事在 GPU 上一趟做完：解码后的 [3,H,W] 张量留在 GPU →
    side 先 flip(180°) → 用预计算的 float 采样网格一次 grid_sample
    （等价于去畸变后再按比例裁剪，只算裁剪区像素）→ 只搬裁剪后的小图回 CPU。
    非 CUDA 时回退 CPU：cv2.rotate + Undistorter.apply(crop=box)。
    """

    def __init__(self, inner, head_calib, side_calib,
                 head_crop=(0.15, 0.25, 0.35, 0.2),
                 side_crop=(0.15, 0.10, 0.15, 0.20),
                 calib_size=(1920, 1080), scale=1.0):
        self._inner = inner
        self._head_u = Undistorter(head_calib, calib_size, scale)
        self._side_u = Undistorter(side_calib, calib_size, scale)
        self._head_crop = list(head_crop)
        self._side_crop = list(side_crop)
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._gpu = self._device.type == 'cuda'
        # (cam, h, w) -> 采样网格 [1, oh, ow, 2]；分辨率/标定/裁剪不变时只建一次
        self._grids: dict[tuple[str, int, int], torch.Tensor] = {}

    def _grid_for(self, cam: str, height: int, width: int) -> torch.Tensor:
        key = (cam, height, width)
        grid = self._grids.get(key)
        if grid is None:
            undistorter = self._head_u if cam == 'head' else self._side_u
            ratio = self._head_crop if cam == 'head' else self._side_crop
            # 裁剪在去畸变之后（纯切片），用与 CPU 路径同一套比例/取整规则
            box = crop_box_pixels(ratio, width, height)
            map_x, map_y = undistorter.float_maps(height, width, crop=box)
            # 像素坐标 -> grid_sample 的 [-1, 1] 归一化坐标（align_corners=True）
            gx = torch.from_numpy(map_x) * (2.0 / (width - 1)) - 1.0
            gy = torch.from_numpy(map_y) * (2.0 / (height - 1)) - 1.0
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).to(self._device)
            self._grids[key] = grid
        return grid

    def _preprocess_gpu(self, cam: str, image) -> np.ndarray:
        if isinstance(image, torch.Tensor) and image.dim() == 3:
            chw = image                                  # [3,H,W] RGB uint8，已在 GPU
        else:                                            # 兜底：numpy [H,W,3] RGB
            chw = torch.from_numpy(
                np.ascontiguousarray(image)).to(self._device).permute(2, 0, 1)
        height, width = int(chw.shape[1]), int(chw.shape[2])
        grid = self._grid_for(cam, height, width)
        src = chw.unsqueeze(0).to(torch.float32)
        if cam == 'side':
            # 侧相机倒装；翻转必须在去畸变之前（与客户端旧顺序一致）
            src = torch.flip(src, dims=[2, 3])
        out = F.grid_sample(src, grid, mode='bilinear', padding_mode='zeros',
                            align_corners=True)
        out = out[0].round_().clamp_(0, 255).to(torch.uint8)
        return out.permute(1, 2, 0).contiguous().cpu().numpy()   # [oh,ow,3] RGB

    def _preprocess_cpu(self, cam: str, bgr: np.ndarray) -> np.ndarray:
        undistorter = self._head_u if cam == 'head' else self._side_u
        ratio = self._head_crop if cam == 'head' else self._side_crop
        if cam == 'side':
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        box = crop_box_pixels(ratio, bgr.shape[1], bgr.shape[0])
        return undistorter.apply(bgr, crop=box)

    def __call__(self, obs):
        obs = dict(obs)
        if self._gpu:
            obs['cam_head'] = self._preprocess_gpu('head', obs['cam_head'])
            obs['cam_side'] = self._preprocess_gpu('side', obs['cam_side'])
        else:
            # CPU 兜底：decode_image 返回 BGR，几何后再转 RGB（下游 PIL 按 RGB 读）
            for cam in ('cam_head', 'cam_side'):
                img = self._preprocess_cpu(cam, np.ascontiguousarray(obs[cam]))
                obs[cam] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self._inner(obs)

    def __getattr__(self, name):
        # 透传 inner 的属性，尤其是 zmq_server 里用到的 last_raw_state
        return getattr(self._inner, name)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=DEFAULT_CFG)
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=5555)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--ckpt', default=None)
    p.add_argument('--rtc', default='auto', choices=('auto', 'on', 'off'),
                   help='RTC 开关；auto=用 config 的 inference.rtc')
    return p.parse_args()


def main() -> int:
    args = parse_args()
    configure_inference_attention_defaults()

    cfg = Config.fromfile(args.config)
    section = cfg.inference
    ckpt = args.ckpt or section['ckpt_path']
    print(f'[serve] ckpt = {ckpt}', flush=True)

    # 顶层 `rtc = dict(...)` 是唯一配置源；inference.rtc 仅作兼容回退。
    rtc_cfg = dict(cfg.get('rtc') or section.get('rtc') or {})
    if args.rtc != 'auto':
        rtc_cfg['enabled'] = args.rtc == 'on'
    print(f'[serve] rtc = {rtc_cfg or "disabled"}', flush=True)

    vla = build_vla_from_cfg(cfg.inference_model)
    state = load_file(ckpt, device='cpu')
    missing, unexpected = vla.load_state_dict(state, strict=False)
    print(f'[serve] weights loaded  missing={len(missing)} '
          f'unexpected={len(unexpected)}', flush=True)
    vla = vla.to(args.device).eval()

    # PrivateInferenceDataset 必填 norm_stats / model_path；
    # ROS 版由 ros_server._prepare_dataset_config 注入，这里手工补。
    ds_cfg = dict(section['dataset'])
    stats_path = Path(ckpt).parent.parent / 'dataset_statistics.json'
    ds_cfg.setdefault('norm_stats', str(stats_path))
    ds_cfg.setdefault('model_path', str(Path.cwd()))
    print(f'[serve] stats = {stats_path}  exists={stats_path.exists()}',
          flush=True)
    dataset = build_dataset_from_cfg(ds_cfg)
    base = Path(__file__).resolve().parent
    dataset = _RemotePreprocessDataset(
        dataset,
        head_calib=str(base / "calibration_files" / "H190XA-I07240736-cali_param.yaml"),
        side_calib=str(base / "calibration_files" / "0002-cali_param.yaml"),
        # 以下三项必须与有客户端 excavator_operator.yaml 完全一致
        head_crop=(0.15, 0.25, 0.35, 0.2),
        side_crop=(0.15, 0.10, 0.15, 0.20),
        calib_size=(1920, 1080),
        scale=1.0,
    )
    print(f"[serve] preprocess head_crop={dataset._head_crop} side_crop={dataset._side_crop}",
          flush=True)
    with stats_path.open('r', encoding='utf-8') as stream:
        vla.norm_stats = json.load(stream)
    denorm_cfg = dict(section['denormalize_action'])
    denorm_cfg['norm_stats'] = str(stats_path)
    denorm = build_transform_from_cfg(denorm_cfg)
    task_suite = cfg.get('themis', {}).get('transport', {}).get(
        'unnorm_key', 'private')

    server = create_server(
        vla,
        dataset=dataset,
        denormalize_action=denorm,
        task_suite_name=task_suite,
        host=args.host,
        port=args.port,
        device=args.device,
        mixed_precision_dtype=torch.bfloat16,
        rtc_config=rtc_cfg or None,
    )
    print(f'[serve] ready on tcp://{args.host}:{args.port} '
          f'(task_suite={task_suite})', flush=True)
    server.run()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
