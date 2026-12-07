# ELLOBOT-SORTER Container
# High-speed delta robot — Jetson Orin Nano (40 TOPS) MANDATORY
# Latency-critical: <8ms inference, 60 Hz control loop
#
# Build: docker build -t ellobot/sorter:latest -f docker/ellobot_sorter/Dockerfile .

FROM ellobot/base:latest

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-image-pipeline \
    # Real-time scheduling support
    linux-tools-$(uname -r) \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir pyzbar==0.1.9

ARG ENGINE_PATH=/opt/ellobot/engines/orin_nano/ellobot_sorter.engine
COPY ${ENGINE_PATH} /models/ellobot_sorter.engine 2>/dev/null || true
COPY examples/ELLOBOT-SORTER/ /app/examples/ELLOBOT-SORTER/

USER ellobot
ENV ROBOT_TYPE=ELLOBOT_SORTER
# Enable real-time CPU scheduling for 60 Hz control loop
ENV ELLOBOT_RT_PRIORITY=90

CMD ["python3", "-m", "gr00t.eval.run_gr00t_server", \
     "--embodiment-tag", "ELLOBOT_SORTER", \
     "--model-path", "/models/ellobot_sorter.engine", \
     "--inference-mode", "tensorrt"]

LABEL org.ellobot.robot="sorter" \
      org.ellobot.compute="orin-nano" \
      org.ellobot.version="1.0" \
      org.ellobot.latency-critical="true"
