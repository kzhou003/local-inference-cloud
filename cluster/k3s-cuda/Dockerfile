# k3s node image that can run GPU pods.
# k3d starts this image as a Docker container with --gpus all; the NVIDIA hook on the host
# injects the driver into the node container, and the toolkit installed here lets the
# node's own containerd hand the GPU to pods (k3s detects nvidia-container-runtime at
# start-up and creates the "nvidia" RuntimeClass by itself).
ARG K3S_TAG=v1.35.5-k3s1
ARG CUDA_TAG=12.8.1-base-ubuntu24.04
FROM rancher/k3s:${K3S_TAG} AS k3s
FROM nvidia/cuda:${CUDA_TAG}

RUN apt-get update && apt-get install -y --no-install-recommends curl gnupg ca-certificates \
 && curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
 && curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list \
 && apt-get update && apt-get install -y --no-install-recommends nvidia-container-toolkit \
 && rm -rf /var/lib/apt/lists/*

# Ubuntu's /bin is a symlink to /usr/bin; k3s needs a real /bin holding its own binaries
# (k3s, containerd, runc, CNI plugins in /bin/aux). Ubuntu's tools stay reachable in /usr/bin.
RUN rm /bin && mkdir /bin
COPY --from=k3s /bin /bin

VOLUME /var/lib/kubelet
VOLUME /var/lib/rancher/k3s
VOLUME /var/lib/cni
VOLUME /var/log
ENV PATH="$PATH:/bin/aux"
ENV CRI_CONFIG_FILE=/var/lib/rancher/k3s/agent/etc/crictl.yaml
ENTRYPOINT ["/bin/k3s"]
CMD ["agent"]
