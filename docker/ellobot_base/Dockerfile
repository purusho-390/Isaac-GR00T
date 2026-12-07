# ELLOBOT Base Image
# Shared foundation for all 6 ELLOBOT robot containers.
# Built on NVIDIA L4T (Linux for Tegra) with TensorRT + ROS 2 Humble.
#
# Build: docker build -t ellobot/base:latest -f docker/ellobot_base/Dockerfile .

FROM nvcr.io/nvidia/l4t-tensorrt:r10.14.1-py3

# ── System dependencies ───────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    # ROS 2 Humble
    ros-humble-ros-base \
    ros-humble-cyclonedds \
    python3-colcon-common-extensions \
    # Networking & messaging
    mosquitto-clients \
    # Utilities
    curl wget git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ───────────────────────────────────────────────────
RUN pip3 install --no-cache-dir \
    pyzmq==27.0.1 \
    paho-mqtt==1.6.1 \
    grpcio==1.62.0 \
    grpcio-tools==1.62.0 \
    numpy==1.26.4 \
    opencv-python-headless==4.9.0.80 \
    prometheus-client==0.20.0

# ── GR00T policy client ───────────────────────────────────────────────────
WORKDIR /app
COPY gr00t/ /app/gr00t/
COPY pyproject.toml /app/
RUN pip3 install --no-cache-dir -e . --no-deps

# ── ROS 2 environment ─────────────────────────────────────────────────────
ENV ROS_DOMAIN_ID=42
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
RUN echo "source /opt/ros/humble/setup.bash" >> /etc/bash.bashrc

# ── Runtime user (non-root) ───────────────────────────────────────────────
RUN useradd -m -u 1000 ellobot
USER ellobot
WORKDIR /app

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python3 -c "from gr00t.policy.server_client import PolicyClient; print('ok')"
