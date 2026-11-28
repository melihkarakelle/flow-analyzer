import warnings

# numpy 2.x on this macOS build raises spurious FP warnings from Accelerate matmul
warnings.filterwarnings("ignore", message=r".*encountered in matmul")
