# RUN: %PYTHON %s
"""Only register retired ATen overloads when the installed torch exposes them."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph.operation import CholeskyOp, KthValueOp

# PyTorch 2.10 exposes cholesky and kthvalue.dimname. Newer versions can
# remove either a full packet or just one overload from a retained packet.
with patch.multiple(
    torch.ops.aten,
    create=True,
    cholesky=SimpleNamespace(default=object()),
    kthvalue=SimpleNamespace(dimname=object()),
):
    mapping = DynamoCompiler()._ops_map
    assert mapping["cholesky.default"] is CholeskyOp
    assert mapping["kthvalue.dimname"] is KthValueOp
    assert "kthvalue.dimname_out" not in mapping

mapping = DynamoCompiler()._ops_map
for packet, overloads in (
    ("cholesky", ("default",)),
    ("kthvalue", ("dimname", "dimname_out")),
    ("logcumsumexp", ("dimname", "dimname_out")),
    ("median", ("names_dim", "names_dim_values")),
    ("nanmedian", ("names_dim", "names_dim_values")),
    ("mode", ("dimname", "dimname_out")),
):
    for overload in overloads:
        assert (f"{packet}.{overload}" in mapping) == hasattr(
            getattr(torch.ops.aten, packet, None), overload
        )
