# ELLOBOT-PICKER Container
# 6-DOF manipulation arm — Jetson AGX Orin (275 TOPS) MANDATORY
#
# Build: docker build -t ellobot/picker:latest -f docker/ellobot_picker/Dockerfile .

FROM ellobot/base:latest

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-moveit \
    ros-humble-realsense2-camera \
    ros-humble-ros2-control \
    ros-humble-ros2-controllers \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
    graspnetAPI==1.2.13 \
    pytransform3d==3.5.0

ARG ENGINE_PATH=/opt/ellobot/engines/agx_orin/ellobot_picker.engine
COPY ${ENGINE_PATH} /models/ellobot_picker.engine 2>/dev/null || true
COPY examples/ELLOBOT-PICKER/ /app/examples/ELLOBOT-PICKER/

USER ellobot
ENV ROBOT_TYPE=ELLOBOT_PICKER
ENV MODEL_PATH=/models/ellobot_picker.engine

CMD ["python3", "-m", "gr00t.eval.run_gr00t_server", \
     "--embodiment-tag", "ELLOBOT_PICKER", \
     "--model-path", "/models/ellobot_picker.engine", \
     "--inference-mode", "tensorrt"]

LABEL org.ellobot.robot="picker" \
      org.ellobot.compute="agx-orin" \
      org.ellobot.version="1.0"
