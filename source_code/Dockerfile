FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG UID=1000
ARG GID=1000

RUN apt-get update && apt-get install -y --no-install-recommends \
        openmpi-bin libopenmpi-dev \
        openssh-server openssh-client \
        python3 python3-pip python3-venv python3-dev build-essential \
        python3-numpy python3-mpi4py python3-matplotlib python3-pytest \
        procps iputils-ping ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN (userdel -r ubuntu 2>/dev/null || true) \
 && groupadd -g ${GID} student \
 && useradd -m -u ${UID} -g ${GID} -s /bin/bash student \
 && usermod -p '*' student \
 && mkdir -p /home/student/work && chown student:student /home/student/work

RUN mkdir -p /run/sshd /home/student/.ssh && ssh-keygen -A \
 && ssh-keygen -t ed25519 -N "" -f /home/student/.ssh/id_ed25519 \
 && cp /home/student/.ssh/id_ed25519.pub /home/student/.ssh/authorized_keys \
 && chown -R student:student /home/student/.ssh \
 && chmod 700 /home/student/.ssh && chmod 600 /home/student/.ssh/id_ed25519 /home/student/.ssh/authorized_keys \
 && printf 'Host *\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n' \
        > /etc/ssh/ssh_config.d/mpi.conf \
 && printf 'PasswordAuthentication no\nPubkeyAuthentication yes\nPermitRootLogin no\nAllowUsers student\n' \
        > /etc/ssh/sshd_config.d/mpi.conf

RUN python3 -c "import numpy, mpi4py, matplotlib, pytest; print('numpy', numpy.__version__, '| mpi4py', mpi4py.__version__, '| matplotlib', matplotlib.__version__, '| pytest', pytest.__version__)" \
 && mpirun --version | head -1

ENV OMPI_MCA_btl_vader_single_copy_mechanism=none \
    OMPI_MCA_btl_base_warn_component_unused=0 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONDONTWRITEBYTECODE=1

COPY start_ssh_server_when_container_starts.sh /usr/local/bin/start_ssh_server_when_container_starts.sh
RUN chmod +x /usr/local/bin/start_ssh_server_when_container_starts.sh

WORKDIR /home/student/work
EXPOSE 22
ENTRYPOINT ["/usr/local/bin/start_ssh_server_when_container_starts.sh"]
