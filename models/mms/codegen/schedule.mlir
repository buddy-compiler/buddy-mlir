// Licensed under the Apache License, Version 2.0.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    // Keep the convolution reduction order and traverse adjacent samples.
    %convs = transform.structured.match ops{["linalg.conv_1d_ncw_fcw"]} in %root : (!transform.any_op) -> !transform.any_op
    %generic = transform.structured.generalize %convs : (!transform.any_op) -> !transform.any_op
    transform.structured.interchange %generic iterator_interchange = [1, 0, 3, 4, 2] : (!transform.any_op) -> !transform.any_op

    // Shorter partial sums reduce rounding error in softmax and layer norm.
    %reduce = transform.structured.match ops{["linalg.reduce"]} in %root : (!transform.any_op) -> !transform.any_op
    %parts:4 = transform.structured.split_reduction %reduce <split_factor = 16, insert_split_dimension = 2>
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
