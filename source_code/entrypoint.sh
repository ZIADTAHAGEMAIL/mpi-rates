#!/usr/bin/env bash
# sshd in the foreground: lets mpirun on node0 start ranks on node1/node2 and satisfies the ssh-keyscan healthcheck.
set -e
mkdir -p /run/sshd
exec /usr/sbin/sshd -D -e
