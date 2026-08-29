# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2026, Tsinghua University and ByteDance Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Policy weights live in models/; training runs still write TensorBoard under logs/."""

import glob
import os


POLICY_ROOTS = ("models", "logs")


def latest_policy_checkpoint():
    """Newest .pth, preferring models/ over logs/."""
    for root in POLICY_ROOTS:
        hits = glob.glob(os.path.join(root, "**", "*.pth"), recursive=True)
        if hits:
            return sorted(hits, key=os.path.getmtime)[-1]
    raise FileNotFoundError("No .pth found under models/ or logs/. Put the policy in rl_play/code/models/")
