# RUN: %PYTHON %s 2>&1 | FileCheck %s
#
# DynamoCompiler tells a module's parameters and buffers from runtime inputs
# by where Dynamo found them (an item of a module's _parameters / _buffers),
# not by the name it gives them: runtime inputs named like parameters
# (sampling_parameters, kv_buffers) stay inputs, and the module's tensors
# are parameters also when the module is an argument of the traced
# function (l_args_0_modules_..., as with transformers 5.26).

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.register_buffer("offset", torch.ones(4))

    def forward(self, x, sampling_parameters, kv_buffers):
        return self.proj(x) * sampling_parameters + kv_buffers + self.offset


def run(net, x, sampling_parameters, kv_buffers):
    return net(x, sampling_parameters, kv_buffers)


net = Net().eval()
inputs = [torch.randn(2, 4), torch.randn(4), torch.randn(2, 4)]


def kinds(label, fn, *args):
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    with torch.no_grad():
        graphs = compiler.importer(fn, *args)
    graph = graphs[0]
    params = compiler.imported_params[graph]
    print(f"{label}: {len(params)} params/buffers, {len(graph.inputs)} inputs")


# CHECK: module: 3 params/buffers, 3 inputs
kinds("module", net, *inputs)
# CHECK: module as argument: 3 params/buffers, 3 inputs
kinds("module as argument", run, net, *inputs)
