from typing import Any

import pytest


@pytest.fixture(scope="session", params=["numpy", "torch"])
def xp(request: pytest.FixtureRequest) -> Any:
    if request.param == "numpy":
        from array_api_compat import numpy as xp_np  # noqa: PLC0415

        return xp_np
    import torch  # noqa: PLC0415
    from array_api_compat import torch as xp_torch  # noqa: PLC0415

    if torch.cuda.is_available():
        torch.set_default_device("cuda")
    return xp_torch
