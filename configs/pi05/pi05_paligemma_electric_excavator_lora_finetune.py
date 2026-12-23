# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

model = dict(
    type='PI05FlowMatching',
    llm_backbone=dict(
        type='ConditionGemmaModel',
        adarms_cond_dim=None,
        attention_bias=False,
        attention_dropout=0.0,
        bos_token_id=2,
        eos_token_id=1,
        head_dim=256,
        hidden_act='gelu_pytorch_tanh',
        hidden_activation='gelu_pytorch_tanh',
        hidden_size=2048,
        initializer_range=0.02,
        intermediate_size=16384,
        max_position_embeddings=8192,
        model_type='gemma',
        num_attention_heads=8,
        num_hidden_layers=18,
        num_key_value_heads=1,
        rms_norm_eps=1e-06,
        rope_theta=10000.0,
        torch_dtype='float32',
        use_cache=True,
        vocab_size=257152,
    ),
    vision_backbone=dict(
        type='SigLIPViTBackbone',
        vision_backbone_id='siglip_224',
        openpi_stem_fp32=True,
        vision_config=dict(
            attention_dropout=0.0,
            hidden_act='gelu_pytorch_tanh',
            hidden_size=1152,
            image_size=224,
            intermediate_size=4304,
            layer_norm_eps=1e-06,
            model_type='siglip_vision_model',
            num_attention_heads=16,
            num_channels=3,
            num_hidden_layers=27,
            patch_size=14,
            projection_dim=2048,
            projector_hidden_act='gelu_fast',
            torch_dtype='float32',
            vision_use_head=False,
        ),
    ),
    projector=dict(
        type='LinearProjector',
        in_dim=1152,
        out_dim=2048,
    ),
    proj_width=1024,
    use_lora=True,
    lora_rank=256,
    lora_alpha=512,
    lora_dropout=0.0,
    lora_target_modules=[  # q/v/k/o_proj, gate/up/down_proj, projector, out_proj, fc1, fc2
        'q_proj','v_proj','k_proj','o_proj',
        'gate_proj','up_proj','down_proj',
        'projector.projector','out_proj','fc1','fc2'],
    modules_to_save=['action_in_proj','action_out_proj','time_mlp_in','time_mlp_out'],
    n_action_steps=20,                       # ★ 必须 == action_window_size  50
    action_in_proj=dict(type='LinearProjector', in_dim=32, out_dim=1024),
    action_out_proj=dict(type='LinearProjector', in_dim=1024, out_dim=32),
    time_mlp_in=dict(type='LinearProjector', in_dim=1024, out_dim=1024),
    time_mlp_out=dict(type='LinearProjector', in_dim=1024, out_dim=1024),
    # Match the OpenPI-aligned RoboCasa flow-matching objective.
    time_sampler='beta',
    time_beta_alpha=1.5,
    time_beta_beta=1.0,
    openpi_fp32_flow=True,
    max_action_dim=32,
    llm_expert=dict(
        type='ConditionGemmaModel',
        attention_bias=False,
        adarms_cond_dim=1024,
        attention_dropout=0.0,
        bos_token_id=2,
        eos_token_id=1,
        head_dim=256,
        hidden_act='gelu_pytorch_tanh',
        hidden_activation='gelu_pytorch_tanh',
        hidden_size=1024,
        initializer_range=0.02,
        intermediate_size=4096,
        max_position_embeddings=8192,
        model_type='gemma',
        num_attention_heads=8,
        num_hidden_layers=18,
        num_key_value_heads=1,
        pad_token_id=0,
        rms_norm_eps=1e-06,
        rope_theta=10000.0,
        torch_dtype='float32',
        transformers_version='4.48.1',
        use_adarms=True,
        use_cache=True,
        vocab_size=257152),
    freeze_llm_backbone=False,
    freeze_vision_backbone=False,
    pretrained_name_or_path=  # noqa: E251
    './checkpoints/pi05_base/model.safetensors',  # noqa: E501
    name_mapping={
        'llm_backbone': 'paligemma_with_expert.paligemma.model.language_model',
        'vision_backbone.vision':
        'paligemma_with_expert.paligemma.model.vision_tower',
        'projector.projector':
        'paligemma_with_expert.paligemma.model.multi_modal_projector.linear',
        'llm_expert': 'paligemma_with_expert.gemma_expert.model',
        'time_mlp_in.projector': 'time_mlp_in',
        'time_mlp_out.projector': 'time_mlp_out',
        'action_in_proj.projector': 'action_in_proj',
        'action_out_proj.projector': 'action_out_proj',
        'llm_backbone.embed_tokens': 'paligemma_with_expert.paligemma.lm_head',
    },
    # params_to_change_dtype=[
    #     'llm_expert.llm.model.layers',
        # 'vlm_backbone.vlm.model.language_model.layers',
        # 'vlm_backbone.vlm.model.vision_tower',
        # 'vlm_backbone.vlm.model.multi_modal_projector',
    # ],  # pi05下该配置无效
    ori_action_dim=4,                        # ★ 7 -> 4
    # Supervise all padded model dimensions, as in OpenPI.
    loss_action_dim=32,                      # ★ 与 UR3 同（也对 padding 维监督）；想只监督 4 维就写 4
    rtc_training_config=dict(
        enabled=True,
        max_delay=7,
        distribution='exponential',  # 'exponential' (recommended) or 'uniform'
        temperature=8.0,  # only used for 'exponential'; larger = flatter 
        #  temperature=1.0
    )
)

# ── 推理模型：kernel 后端（Triton 融合算子 + 单张 CUDA Graph + bf16 静态 buffer）──
# 只换 VLA 类与各子模块的 *Inference 变体：后者是原类的子类，只多一个
# materialize_weights()（把 HF 权重重排成 kernel 布局），forward 完全不变，
# 所以 ckpt 可以原样 load_state_dict；其余结构/维度沿用 model 段。
#   形状固定：num_views / n_action_steps / num_steps / triton_max_prompt_len 定了就不能变。
inference_model = model.copy()
inference_model.update(
    type='PI05FlowMatchingRTCInference',
    num_views=3,                 # ★ head + wrist + side
    triton_max_prompt_len=48,    # prompt 文本 ~15 token + state 4 维离散化，48 够；
                                 # 换更长的 prompt 必须同步调大（超长会 copy 越界报错）
    num_steps=10,                # 去噪步数；调小到 8 可再省 ~20% 推理时间
    llm_backbone=dict(model['llm_backbone'], type='ConditionGemmaInferenceModel'),
    llm_expert=dict(model['llm_expert'], type='ConditionGemmaInferenceModel'),
    vision_backbone=dict(model['vision_backbone'],
                         type='SigLIPViTBackboneInference'),
    projector=dict(model['projector'], type='LinearProjectorInference'),
    action_in_proj=dict(model['action_in_proj'], type='LinearProjectorInference'),
    action_out_proj=dict(model['action_out_proj'],
                         type='LinearProjectorInference'),
    time_mlp_in=dict(model['time_mlp_in'], type='LinearProjectorInference'),
    time_mlp_out=dict(model['time_mlp_out'], type='LinearProjectorInference'),
)

train_dataloader = dict(
    per_device_batch_size=2,  # 8
    per_device_num_workers=16,
    dataset=dict(
        type='DistributedBalancedRepeatingDataset',  # DistributedRepeatingDataset
        # sampling_weights=[3.0, 1.0],
        auto_compute_statistics=dict(        # ★ 替代 dataset_statistics/dataset_statistics_path
            profile='absolute',              # ★ PROFILES 里没有挖机，借 absolute 壳
            state_key='observation.state',
            action_key='actions',            # ★ 复数
            delta_mask=[True, True, True, True],   # ★ 与下面 RelativeActions.mask 必须一致，用绝对角度时注释掉
            # 各个关节如果用绝对角度就写 False，RelativeActions.mask 里对应位置也要改成 False
        ),
        name_mappings={
            'observation.state': ['proprio'],
            'action': ['action'],
        },
        statistic_keys=['observation.state', 'actions'],   # ★ 去掉 timestamp / eepose
        statistic_name='private',
        # datasets=[
        #     dict(
        datasets=dict(
                type='ParquetDataset',
                data_root_path=  # noqa: E251
                [
                    '/home/zmc/work/electric_excavator_datasets/lerobot1130_20_truncate',  # noqa: E501
                    # '/home/zmc/work/electric_excavator_datasets/lerobot1025_white',  # noqa: E501
                ],
                action_key='actions',            # ★ 复数
                transforms=[
                    dict(
                        type='ProcessParquetInputs',
                        parquet_keys=[
                            'observation.state', 'timestamp', 'actions',
                            'info', 'stats', 'action_masks'
                        ],
                        video_keys=['observation.images.head',
                                 'observation.images.wrist',
                                 'observation.images.side'
                                 ],       # ★ 你的两个相机
                        name_mappings={
                            'observation.state': ['states'],
                            'actions': ['actions']
                        }),
                    dict(type='RelativeActions', mask=[True] * 4),         # ★ delta,用绝对角度时注释掉
                    # 绝对false，相对true；与 auto_compute_statistics.delta_mask 必须一致
                    dict(
                        type='NormalizeStatesAndActions',
                        action_dim=None,
                        state_dim=None,
                        state_key='proprio',
                        action_key='action',
                        norm_type='quantile',
                        output_dtype='float32'),
                    dict(type='PreparePromptWithState'),
                    dict[str, str | dict[str, str]](
                        type='ProcessPrompts',
                        max_len=200,
                        tokenizer=dict(
                            type='PretrainedTokenizer',
                            model_path=  # noqa: E251
                            'checkpoints/pi05_base',  # noqa: E501
                            # special_tokens={'pad_token': '<PAD>'}
                        )),
                    dict(type='PadStatesAndActions', model_action_dim=32),
                    dict(
                        type='ResizeImagesWithPad',
                        height=224,
                        width=224,
                        backend='pil'),
                    dict(type='SimpleNormalizeImages'),
                    dict(type='OpenPIImageAugment', base_camera_indices=()),  #没固定视角写成base_camera_indices=()
                    # base_camera_indices=(0, )
                    # brightness=0.35
                ],
                action_window_size=20,
                window_start_idx=0,
                supervise_terminal_padding=True)
        ))

runner = dict(
    type='DDPTrainRunner',
    max_epochs=6,        # ★★ 必须显式写
    max_steps=None,  # 20_000
    # 8 samples/GPU x 4 GPUs x 2 accumulation steps = global batch 64.
    seed=42,
    optimizer=dict(
        type='AdamW',
        lr=2.5e-5,  # 2.5e-5
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-10,
        weight_decay_all_params=True,
        foreach=False,
        fused=True,
    ),
    max_grad_norm=1.0,
    # BF16 compute with FP32 sharded master parameters and reductions.
    collator=dict(
        type='DictCollator',
        keys=['states', 'timestamp', 'images', 'img_masks',
              'lang_tokens', 'lang_masks', 'actions', 'action_masks'],  # ★ 去掉 observation.eepose
        meta_keys=['task_description', 'prompt', 'info', 'stats']),
    sampler=None,
    lr_scheduler=dict(
        type='linear-warmup+cosine-decay',
        schedule_style='openpi',
        warmup_steps=640,  # 1000
        decay_steps=21330,  # 30000
        min_lr=2.5e-6),  # 2.5e-6
    tokenizer=dict(
        type='PretrainedTokenizer',
        model_path=  # noqa: E251
        'checkpoints/pi05_base',
        # special_tokens={'pad_token': '<PAD>'}
    ),
    metric=dict(
        type='VLAMetric',
        active_trackers=('jsonl', 'swanlab'),   # 原来 ('jsonl', 'wandb')
        run_dir='work_dirs',
        window_size=1),
    enable_gradient_checkpointing=True,        # ← 开（libero 也是 True）
    enable_mixed_precision_training=True,
    mixed_precision_dtype='bf16',
    keep_params_fp32=True,
    save_iter_interval=100000,      # 默认 10000 → 20000 步只存 10 次
    max_keep_ckpts=3,             # 默认 2
    save_epoch_interval=2,        # 默认 1
    grad_accumulation_steps=8,  # 8
    static_graph=False
    )

# ── 挖机真机推理配置（仅 ROS2 服务使用） ──────────────────────────────
# 由 themis.ros_server.dataset_section='inference' 选中，实际只消费 3 个键：
#   ckpt_path / dataset / denormalize_action
#
# 口径必须与训练一致：lerobot0930（fps=10 / j0–j3 / delta / 未去畸变鱼眼图）。
# 统计量：<ckpt 同级>/dataset_statistics.json，顶层键 'private'。
# 两个合法 prompt（填给 excavator_operator 的 prompt 参数，须逐字一致）：
#   'pick up the coffee and place it on the left table'
#   'pick up the water and place it on the left table'
inference = dict(
    ckpt_path=  # noqa: E251
    'work_dirs/exc_1130/checkpoints/'
    'step-006246-epoch-002-loss=0.0054.safetensors',
    dataset=dict(
        type='ExcavatorPrivateInferenceDataset',   # PrivateInferenceDataset + last_raw_state
        img_keys=['cam_head', 'cam_wrist', 'cam_side'],        # 顺序须与 themis.transport.image_keys 一致
        # 默认 True 会把 model_path 注入每个 transform，PadStatesAndActions 不认该参数会报
        # TypeError；下面 tokenizer 已显式写了 model_path，这里关掉注入即可。
        inject_model_path=False,
        transforms=[
            dict(
                type='NormalizeStatesAndActions',
                state_dim=None,
                state_key='proprio',
                action_key='action',
                norm_type='quantile',
                output_dtype='float32'),
            dict(type='PreparePromptWithState'),
            dict[str, str | dict[str, str]](
                type='ProcessPrompts',
                max_len=200,
                tokenizer=dict(
                    type='PretrainedTokenizer',
                    model_path=  # noqa: E251
                    'checkpoints/pi05_base',
                    # special_tokens={'pad_token': '<PAD>'}
                )),
            dict(type='PadStatesAndActions', model_action_dim=32),
            dict(
                type='ResizeImagesWithPad',
                height=224,
                width=224,
                backend='pil'),
            dict(type='SimpleNormalizeImages'),
        ]),
    denormalize_action=dict(
        type='DenormalizeDeltaAction',
        norm_type='quantile',
        action_dim=4,
        delta_action_mask=[True] * 4,  # 使用绝对角度时注释此行
        # 各关节使用绝对角度false，使用相对角度true；与 RelativeActions.mask 和auto_compute_statistics.mask必须一致
    ),
)

# ── ROS 2 服务端（FluxThemis 协议，本方案采用） ───────────────────────
# 只被 scripts/ros_inference_server.py 读取；inference 段已裁到它真正需要的 3 个键。
#
# 启动（GPU 机）：
#   source /opt/ros/humble/setup.bash
#   source ~/work/electric_excavator/install/setup.bash   # 里面含 excavator_interfaces
#   cd ~/work/FluxVLA
#   /home/zmc/.conda/envs/fluxvla/bin/python scripts/ros_inference_server.py \
#     --config configs/pi05/pi05_paligemma_electric_excavator_lora_finetune.py \
#     --ros-version 2 --device cuda:0
# 机器人侧（另开终端，同样 source 上面两个 setup）：
#   ros2 run excavator_vla_client excavator_operator --ros-args \
#     --params-file $(ros2 pkg prefix excavator_vla_client)/share/excavator_vla_client/config/excavator_operator.yaml
#   然后发 start：ros2 topic pub --once /excavator_vla/operator_command \
#     std_msgs/msg/String "{data: start}"
themis = dict(
    transport=dict(
        service_name='/fluxvla/predict_action',
        timeout_s=30.0,
        image_keys=['cam_head', 'cam_wrist', 'cam_side'],   # ★ 顺序须与 dataset.img_keys 完全一致
        state_keys=['qpos'],                    # ★ PrivateInferenceDataset 固定读 'qpos'
        unnorm_key='private',                   # 与 dataset_statistics.json 顶层键一致
        image_encoding='rgb8',                  # 客户端必须发 rgb8 裸图
    ),
    ros_server=dict(
        ros_version=2,
        node_name='fluxvla_excavator_server',
        dataset_section='inference',            # 复用上面的 inference.dataset / denormalize_action
        device='cuda:0',
        mixed_precision_dtype='bf16',
        enable_mixed_precision=True,
        model_outputs_environment_actions=False,
        denormalize_context=dict(task_suite_name='private'),
        workers=dict(
            startup_timeout_s=900.0,
            request_timeout_s=120.0,
            lease_timeout_s=900.0,
        ),
    ),
)


# ── RTC（Real-Time Chunking，推理期前缀条件）─────────────────────────────
# 生效条件：enabled=True 且客户端在 obs 里上报 rtc_done_steps / rtc_prefix_len；
# 旧客户端不上报时自动退化为同步 chunk 推理（行为与改造前完全一致）。
rtc = dict(
    enabled=True,
    method='prefix',   # 软约束：pin 前 rtc_prefix_len 步 + 重叠区按权重拉回
    # lam=1.0,             # 每步拉回比例，必须 1.0（<1 会被模型自身推力顶穿）
)
