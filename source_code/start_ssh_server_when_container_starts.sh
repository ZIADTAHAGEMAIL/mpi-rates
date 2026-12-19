#!/usr/bin/env bash
set -e
mkdir -p /run/sshd
exec /usr/sbin/sshd -D -e
