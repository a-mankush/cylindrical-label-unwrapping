"""The pipeline's one external seam.

    run(images, *, debug=False, baseline=False) -> Result

Takes the 4 views in order, already decoded (BGR uint8). Does no file I/O, prints nothing:
warnings come back as data on the Result, and errors are raised as PipelineError.
"""
from dataclasses import dataclass, field
import json

import numpy as np

from .errors import Warning
from .locate import Located, locate


@dataclass
class Result:
    located: Located
    warnings: list[Warning] = field(default_factory=list)

    def report(self) -> dict:
        """Every estimated quantity, metric and warning, as plain JSON-ready data."""
        views = []
        for i, sil in enumerate(self.located.silhouettes):
            views.append(dict(
                view=i + 1,
                silhouette=dict(left=dict(a=sil.left.a, b=sil.left.b), right=dict(a=sil.right.a, b=sil.right.b),
                                band=list(sil.band), residual_px=list(sil.residual_px)),
            ))
        return dict(views=views, warnings=[dict(stage=w.stage, message=w.message, value=w.value) for w in self.warnings])

    def to_json(self) -> str:
        return json.dumps(self.report(), indent=2, default=float)


def run(images: list[np.ndarray], *, debug: bool = False, baseline: bool = False) -> Result:
    located = locate(images)
    return Result(located=located, warnings=list(located.warnings))
