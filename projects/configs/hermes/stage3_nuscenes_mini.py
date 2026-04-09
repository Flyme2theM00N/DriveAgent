# nuScenes v1.0-mini — 推荐使用方案 B（temporal pkl + 过滤），与 HERMES stage3 的 prev/can_bus 一致。
#
# 1) Symlink HERMES data root to your mini folder, e.g.:
#      cd submodules/HERMES && mkdir -p data && ln -sfn ../../data/NuScenes-Mini data/nuscenes
# 2) 下载 HF 的 nuscenes_infos_temporal_train.pkl / nuscenes_infos_temporal_val.pkl 到 data/nuscenes/
#    （见 submodules/HERMES/docs/Data.md）
# 3) 从仓库根目录运行方案 B 脚本生成 *_mini.pkl:
#      python scripts/filter_nuscenes_temporal_infos_to_mini.py \\
#        --mini-root data/NuScenes-Mini \\
#        --temporal-val submodules/HERMES/data/nuscenes/nuscenes_infos_temporal_val.pkl \\
#        --temporal-train submodules/HERMES/data/nuscenes/nuscenes_infos_temporal_train.pkl \\
#        --out-dir submodules/HERMES/data/nuscenes
#
# 4) OmniDrive / NuInteractCaption 若放在 data/NuScenes-Mini/ 下（与 mini 同目录）：
#    - 本配置已设置 model.omnidrive_root 指向该 omnidrive_nusc（相对 submodules/HERMES 工作目录）。
#    - stage3 训练管线仍使用 ./data/omnidrive_nusc/...，可在 HERMES/data 下建软链，例如：
#        cd submodules/HERMES/data
#        ln -sfn ../../../data/NuScenes-Mini/omnidrive_nusc omnidrive_nusc
#    - NuInteractCaption 主要用于 stage2-1 等；若需训练 stage2-1，同样可：
#        ln -sfn ../../../data/NuScenes-Mini/NuInteractCaption NuInteractCaption
#
# 备选（方案 A）：MMDet3D create_data 仅生成无 prev/next 的标准 pkl，需自行补字段；不推荐。
#
# Training: default stage3 train pipeline includes LoadAnnoatationVQA (OmniDrive paths).
#   Full training still needs omnidrive_nusc zips per Data.md. For inference/test only, OK.

_base_ = ["./stage3.py"]

# 与 data/nuscenes -> NuScenes-Mini 并列：omnidrive 在 DriveLikeAHuman/data/NuScenes-Mini/omnidrive_nusc
# （在 submodules/HERMES 下执行 torchrun 时相对路径为 ../../data/...）
_omnidrive_root = "../../data/NuScenes-Mini/omnidrive_nusc"

data_root = "data/nuscenes/"
data = dict(
    train=dict(ann_file=data_root + "nuscenes_infos_temporal_train_mini.pkl"),
    val=dict(ann_file=data_root + "nuscenes_infos_temporal_val_mini.pkl"),
    test=dict(ann_file=data_root + "nuscenes_infos_temporal_val_mini.pkl"),
)

model = dict(omnidrive_root=_omnidrive_root)
