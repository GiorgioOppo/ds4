FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libegl1 libgl1 libegl-mesa0 libgl1-mesa-dri && rm -rf /var/lib/apt/lists/*
ENV EGL_PLATFORM=surfaceless
