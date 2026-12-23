# SeeBelow (IROS 2024): CPU-only check of the search and evaluation code on a simulated phantom.
# No robot, camera, force sensor or recorded data is needed (none has been published).
#
#   docker build -t seebelow-demo .
#   docker run --rm seebelow-demo
#
# Keep the generated trials and scores:
#   mkdir -p out && chmod 777 out
#   docker run --rm -v "$PWD/out:/out" -e SEEBELOW_OUT=/out seebelow-demo
FROM python:3.9-slim-bookworm

RUN apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        git libegl1 libgl1 libgomp1 libusb-1.0-0 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

# Versions of early 2024; one layer per large download.
RUN pip install --no-cache-dir --retries 10 --timeout 60 "numpy==1.24.4" "scipy==1.11.4"
RUN pip install --no-cache-dir --retries 10 --timeout 60 "matplotlib==3.8.3"
RUN pip install --no-cache-dir --retries 10 --timeout 60 "open3d-cpu==0.17.0"
# click and rerun-sdk are imported by scripts/eval_dataset.py but missing in setup.py.
RUN pip install --no-cache-dir --retries 10 --timeout 60 \
    "click==8.1.7" "rerun-sdk==0.14.1" "tqdm==4.66.2" "pyyaml==6.0.1"

RUN useradd --create-home demo
WORKDIR /opt/seebelow
COPY --chown=demo:demo . .
# --no-deps: the remaining requirements are the robot, camera and force-sensor drivers.
RUN pip install --no-cache-dir --no-deps -e .

# Tumour models: the authors' own files, from an earlier commit of this repository.
RUN git clone --quiet --filter=blob:none --no-checkout \
        https://github.com/raghavauppuluri13/seebelow.git /tmp/history \
    && mkdir -p /opt/tumors \
    && git -C /tmp/history show c99547b:rpal/meshes/tumor_hemisphere.stl > /opt/tumors/hemisphere.stl \
    && git -C /tmp/history show c99547b:rpal/meshes/tumor_crescent.stl > /opt/tumors/crescent.stl \
    && rm -rf /tmp/history

ENV MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
USER demo
CMD ["python", "docker/demo/run_demo.py"]
