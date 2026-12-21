# ===- graph_rewriter.py - Shared graph rewrites for external kernels ------//
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Graph and parameter edits used when replacing operators with kernels."""

import numpy
import torch

from ..operation import (
    AddMMOp,
    CallExternalOp,
    MatmulOp,
    OutputOp,
    PlaceholderOp,
)
from ..type import TensorDType


class GraphRewriter:
    """Edit a graph in place and register external kernels with F32 results."""

    def __init__(self, graph, *, call_prefix: str):
        self.g = graph
        self.refs = graph._params_ref
        self.kernels = {}
        self.uid = 0
        self.call_prefix = call_prefix

    def param_index(self, name):
        for i, p in enumerate(self.g.params):
            if p.name == name:
                return i
        return None

    def weight(self, name) -> numpy.ndarray:
        return self.refs[self.param_index(name)].detach().float().numpy()

    def set_param(self, name, array: numpy.ndarray, dtype: TensorDType):
        i = self.param_index(name)
        node = self.g.node_table[name]
        node.tensor_meta["shape"] = torch.Size(list(array.shape))
        node.tensor_meta["dtype"] = dtype
        self.refs[i] = torch.from_numpy(numpy.ascontiguousarray(array))

    def unlink(self, node):
        for p in node._parents:
            pn = self.g.node_table.get(p)
            if pn is not None and node.name in pn._children:
                pn._children.remove(node.name)

    def delete(self, node):
        """Delete a node whose children are all gone."""
        assert not node._children, (node.name, node._children)
        self.unlink(node)
        self.g.delete_node(node, [])

    def link(self, node, parents):
        node._parents = list(parents)
        for p in parents:
            self.g.node_table[p]._children.append(node.name)

    def insert_before(self, anchor, node):
        idx = self.g.body.index(anchor)
        self.g.body.insert(idx, node)
        self.g.node_table[node.name] = node
        # body indices of inputs / params after idx shift by one
        self.g._inputs = [i + 1 if i >= idx else i for i in self.g._inputs]
        self.g._fake_params = [
            i + 1 if i >= idx else i for i in self.g._fake_params
        ]

    def replace(self, old, new):
        """Put `new` in place of `old` (same name): keeps old's children."""
        assert new.name == old.name
        self.unlink(old)
        idx = self.g.body.index(old)
        self.g.body[idx] = new
        self.g.node_table[new.name] = new
        new._children = old._children

    def call(self, spec, args, out_shapes, anchor):
        self.kernels[spec["name"]] = spec
        self.uid += 1
        multi = len(out_shapes) > 1
        node = CallExternalOp(
            call_func_name=spec["name"],
            args=args,
            args_index=[0] * len(args),
            tensor_meta={
                "shape": (
                    [list(s) for s in out_shapes]
                    if multi
                    else list(out_shapes[0])
                ),
                "dtype": (
                    [TensorDType.Float32] * len(out_shapes)
                    if multi
                    else TensorDType.Float32
                ),
            },
            name=f"{self.call_prefix}_{self.uid}",
            written_args=[],  # the kernels only read their arguments
        )
        self.insert_before(anchor, node)
        self.link(node, args)
        return node

    @staticmethod
    def _weight_arg(node):
        if isinstance(node, MatmulOp):
            return 0, 1, None
        if isinstance(node, AddMMOp):
            return 1, 2, 0
        return None

    def is_linear(self, node):
        pos = self._weight_arg(node)
        if pos is None:
            return False
        w = str(node.args[pos[1]])
        return (
            isinstance(self.g.node_table.get(w), PlaceholderOp)
            and self.param_index(w) is not None
        )

    def remove_dead(self):
        """Delete computed nodes nothing uses (outputs are children)."""
        changed = True
        while changed:
            changed = False
            for node in list(self.g.body):
                if isinstance(node, (PlaceholderOp, OutputOp)):
                    continue
                if not node._children:
                    self.delete(node)
                    changed = True
