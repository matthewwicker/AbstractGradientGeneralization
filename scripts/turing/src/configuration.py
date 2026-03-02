"""
Extended config for experiments with additional fields fully specifying experiment runs.
"""

import abstract_gradient_training as agt


class Config(agt.AGTConfig):
    """Extended configuration object for experiments that stores a couple additional fields."""

    dropout: float
    hidden_lay: int
    hidden_size: int
    batchsize: int
    seed: int
    poisoning_scale: float
    poisoning_type: str
    poisoning_target_idx: int
    ttype: str
    dataset: str
    n_features: int
    cache_path: str
    n_classes: int
    n_iters: int
