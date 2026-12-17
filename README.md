# Spacecraft segmentation and depth estimation

Training code for segmenting a spacecraft and estimating its depth, normalised over the target, from a single image.
The networks are built from the encoder and depth decoder of
[Monodepth2](https://github.com/nianticlabs/monodepth2).

## Pipeline

1. `train_megapose_crop.py`: segments the target coarsely on the full frame and predicts its box.
2. `train_megapose_segdepth.py`: segments the target and estimates its normalised depth (0 = nearest point,
   1 = farthest), on the crop or on the full frame.

The options and all the variants are described at the top of each script.

## Data preparation

    # Megapose: index of the frames and per-spacecraft splits (splits/megapose)
    python megapose_build_index.py --data_root <MegaposeDataset>

    # SPEED+: render the missing depth maps from TANGO.stl
    python speed_render_depth.py --domain synthetic --split train
    python speed_render_depth.py --domain synthetic --split validation

## Training

Use a new `--name` for each run: an existing one has its checkpoints overwritten. Training starts from the Monodepth2 weights in `models/mono_1024x320` (`--init ''` uses ImageNet weights only).

    # crop network
    python train_megapose_crop.py --name <crop_run>

    # segmentation + depth
    python train_megapose_segdepth.py --name <run> --crop_mode gt

    # segmentation only
    python train_megapose_segdepth.py --name <run> --crop_mode gt --w_depth 0 --w_grad 0

    # depth only
    python train_megapose_segdepth.py --name <run> --crop_mode gt --w_seg 0

    # segmentation + depth on SPEED+
    python train_megapose_segdepth.py --name <run> --dataset speed

Add `--frames_per_target 1 --val_frames_per_target 1 --epochs 1 --max_steps_per_epoch 2` for a quick test.

## Evaluation

    python train_megapose_crop.py --export_boxes test --checkpoint models/megapose/<crop_run>/best.pth
    python train_megapose_segdepth.py --eval_only --checkpoint models/megapose/<run>/best.pth \
        --split test --crop_mode pred --pred_boxes models/megapose/<crop_run>/boxes_test.csv

## License

Derived from Monodepth2, © Niantic, Inc. 2019, for non-commercial use only. See [LICENSE](LICENSE).
