# SPDX-License-Identifier: Apache-2.0
"""Verify the network namespace of the Linux pytest container before installation."""

import errno
import fcntl
import json
import os
import socket
import struct
import sys
from pathlib import Path


def main() -> None:
    flags = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        for _, name in socket.if_nameindex():
            # SIOCGIFFLAGS reads this socket's network namespace and
            # distinguishes active links from idle tunnel devices.
            info = fcntl.ioctl(probe, 0x8913, struct.pack("16sH14x", name.encode(), 0))
            flags[name] = struct.unpack_from("H", info, 16)[0]
    routes = {
        r.split()[0]
        for r in Path("/proc/self/net/route").read_text().splitlines()[1:]
        if r.strip()
    }
    ipv6_routes = Path("/proc/self/net/ipv6_route")
    if ipv6_routes.is_file():
        routes.update(
            r.split()[-1] for r in ipv6_routes.read_text().splitlines() if r.strip()
        )
    # UDP connect performs a local route lookup without sending a datagram.
    probes = {}
    for family, address in (
        (socket.AF_INET, "192.0.2.1"),
        (socket.AF_INET6, "2001:db8::1"),
    ):
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as probe:
                probe.connect((address, 9))
        except OSError as exc:
            probes[address] = exc.errno
        else:
            probes[address] = 0
    active = sorted(n for n, value in flags.items() if value & 1)
    offline_vars = {
        n: os.environ.get(n)
        for n in (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "PIP_NO_INDEX",
        )
    }
    proof = {
        "interface_flags": flags,
        "active": active,
        "route_interfaces": sorted(routes),
        "route_probe_errno": probes,
        "offline": offline_vars,
    }
    print(json.dumps(proof, sort_keys=True), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(proof, indent=2) + "\n")
    if active != ["lo"] or routes - {"lo"}:
        raise SystemExit(
            "Offline reuse requires loopback-only active interfaces and routes"
        )
    if any(
        e
        not in {
            errno.ENETUNREACH,
            errno.EHOSTUNREACH,
            errno.EAFNOSUPPORT,
            errno.EADDRNOTAVAIL,
        }
        for e in probes.values()
    ):
        raise SystemExit("Offline reuse unexpectedly resolved an external route")
    if any(v != "1" for v in offline_vars.values()):
        raise SystemExit("Offline environment is incomplete")


if __name__ == "__main__":
    main()
