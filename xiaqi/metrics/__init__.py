"""训练指标到 TensorBoard 的映射和独立写入线程。"""

from .writer import TrainingWriter, scalars

__all__ = ["TrainingWriter", "scalars"]
