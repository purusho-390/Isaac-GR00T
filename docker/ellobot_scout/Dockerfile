# ELLOBOT-SCOUT Container
# Mapping & patrol AMR — Jetson Orin Nano (40 TOPS) or RPi5 + Hailo-8L
#
# Build: docker build -t ellobot/scout:latest -f docker/ellobot_scout/Dockerfile .

FROM ellobot/base:latest

# ── SCOUT-specific ROS 2 packages ────────────────────────────────────────
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-nav2-bringup \
    ros-humble-slam-toolbox \
    ros-humble-velodyne \
    ros-humble-realsense2-camera \
    && rm -rf /var/lib/apt/lists/*

# ── SLAM dependencies (ORB-SLAM3 + KISS-ICP) ─────────────────────────────
RUN pip3 install --no-cache-dir \
    kiss-icp==0.2.10 \
    open3d==0.18.0

# ── TensorRT engine (SCOUT-specific, built on target hardware) ────────────
ARG ENGINE_PATH=/opt/ellobot/engines/orin_nano/ellobot_scout.engine
COPY ${ENGINE_PATH} /models/ellobot_scout.engine 2>/dev/null || true

# ── SCOUT config & rollout ────────────────────────────────────────────────
COPY examples/ELLOBOT-SCOUT/ /app/examples/ELLOBOT-SCOUT/
USER ellobot

# ── Policy server entrypoint ──────────────────────────────────────────────
ENV ROBOT_TYPE=ELLOBOT_SCOUT
ENV MODEL_PATH=/models/ellobot_scout.engine
ENV INFERENCE_MODE=tensorrt

CMD ["python3", "-m", "gr00t.eval.run_gr00t_server", \
     "--embodiment-tag", "ELLOBOT_SCOUT", \
     "--model-path", "/models/ellobot_scout.engine", \
     "--inference-mode", "tensorrt"]

LABEL org.ellobot.robot="scout" \
      org.ellobot.compute="orin-nano" \
      org.ellobot.version="1.0"
