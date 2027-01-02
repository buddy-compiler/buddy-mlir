//===- schedule.mlir - FP32 CPU convolution schedule ---------------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

module attributes {transform.with_named_sequence} {
  // Expose the indexing maps so that elementwise fusion can absorb layout
  // changes on either side of the convolutions before bufferization.
  transform.named_sequence @layouts(%root: !transform.any_op {transform.readonly}) {
    %tr = transform.structured.match ops{["linalg.transpose"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %generic = transform.structured.generalize %tr
      : (!transform.any_op) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @convolutions(%root: !transform.any_op {transform.readonly}) {
    // Reduce a block of eight input channels across the kernel before
    // advancing to the next block. Keep independent output channels adjacent.
    %conv = transform.structured.match ops{["linalg.conv_2d_nhwc_hwcf"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %tiled, %loops:4 = transform.structured.tile_using_for %conv
      tile_sizes [0, 4, 8, 32, 0, 0, 8]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op,
          !transform.any_op, !transform.any_op, !transform.any_op)
    %generic = transform.structured.generalize %tiled
      : (!transform.any_op) -> !transform.any_op
    transform.structured.interchange %generic iterator_interchange = [0, 1, 2, 4, 5, 6, 3]
      : (!transform.any_op) -> !transform.any_op

    %depthwise = transform.structured.match ops{["linalg.depthwise_conv_2d_nhwc_hwcm"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %perChannel = transform.structured.generalize %depthwise
      : (!transform.any_op) -> !transform.any_op
    transform.structured.interchange %perChannel iterator_interchange = [0, 1, 2, 5, 6, 3, 4]
      : (!transform.any_op) -> !transform.any_op
    transform.yield
  }

  // Allow one rounding for a multiply-add without reassociating reductions.
  transform.named_sequence @contract(%root: !transform.any_op {transform.readonly}) {
    %ops = transform.structured.match ops{["arith.mulf", "arith.addf"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %contract = transform.param.constant #arith.fastmath<contract> -> !transform.any_param
    transform.annotate %ops "fastmath" = %contract : !transform.any_op, !transform.any_param
    transform.yield
  }
}
