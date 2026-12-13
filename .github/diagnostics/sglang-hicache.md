# SGLang HiCache NPU diagnostic

This diagnostic compares the two recorded HiCache reload cases run serially with the standard six-worker SGLang NPU suite on the same source SHA, wheel artifacts, and NPU runner.

The canonical focused pytest node IDs are listed in [`sglang-hicache-nodeids.txt`](sglang-hicache-nodeids.txt). The workflow builds wheels once, runs both focused cases without xdist, then runs the full SGLang NPU suite with the normal six-worker `loadgroup` settings. Both runs use the same downloaded wheel artifact and sequential steps in one job.

To run it for a pull request, apply the `hicache-diagnostic` label; the workflow uses the pull request head SHA. To run it manually after the workflow is present on the default branch, dispatch **CI**, choose `sglang-hicache`, and provide the exact source ref. The ordinary pull request test job keeps its existing suite selection and worker settings.
