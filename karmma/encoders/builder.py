from typing import Dict, Type

from torch import nn

from karmma.encoders.ast import AST
from karmma.encoders.stlt import Stlt
from karmma.encoders.swin import Swin


encoder_builder: Dict[str, Type[nn.Module]] = {
    "AST-T": AST,
    "STLT-9": Stlt,
    "STLT-12": Stlt,
    "Swin-T": Swin,
    "Swin-B": Swin,
}
