# services/side_channel_core/config/architectures
Reference model definitions in the `model:` YAML format understood by `src/core/model.py` (`layers:` list or `nodes:` graph). No code loads these files; copy a block into `projects/<P>/config/params.yaml`.

## Contents
```text
architectures/
├── ASCAD_cnn_best.yaml                  # VGG-style 1-D CNN, 5 conv blocks, FC 4096-4096-256 (layers)
├── ASCAD_cnn_best2.yaml                 # CNN variant with computed Linear in_features (layers)
├── ASCAD_resnet.yaml                    # 1-D ResNet as named nodes (nodes)
├── ASCAD_tinyresnet.yaml                # small 1-D ResNet as named nodes (nodes)
├── mlp_best.yaml                        # 6-layer MLP, 200 units, 256-way output (layers)
├── multi_resnet.yaml                    # empty
├── multi_resnet_without_permind.yaml    # single MultiResNetNoPermind layer
├── multi_test.yaml                      # single MultiTest layer
├── resnet_v1.yaml                       # single ResNetV1 (ResNet1D) layer
└── README.md                            # this file
```

## Used by
- No code reads this directory. `utils/flat_size.py` targets `ASCAD_cnn_best2.yaml` through a hard-coded absolute path from an older checkout.

## TODOs
None.
