# services/side_channel_core/deployment
How TraceFlow's training container is built and run.

## Contents
```text
deployment/
├── docker/    # the image (Dockerfile) and the GPU flags of the rootless podman container
└── README.md  # this file
```

## Used by
- `docker/`: the root `Makefile` (`build-image`, `run-stack`, `stack-down`, `kill-build`, `docker-teardown`); see docker/README.md.

## TODOs
None.
