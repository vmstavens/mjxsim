"""The two public modelling paths retain their historical physics defaults."""

import numpy as np
import pytest

import mjxsim
from mjxsim import models


@pytest.mark.parametrize(
    ("factory", "expected_solref"),
    [
        (mjxsim.cable, (0.00001, 3.0)),
        (models.cable, (0.001, 3.0)),
        (mjxsim.pipe, (0.0001, 3.0)),
        (models.pipe, (0.00001, 2.0)),
    ],
)
def test_model_contact_defaults(factory, expected_solref):
    model = factory().compile()
    np.testing.assert_allclose(
        model.geom_solref, np.tile(expected_solref, (model.ngeom, 1))
    )


def test_legacy_cable_matches_public_cable_apart_from_contact():
    kwargs = {"count": 4, "size": 0.4, "prefix": "test:", "initial": "free"}
    standard = mjxsim.cable(**kwargs).compile()
    legacy = models.cable(**kwargs).compile()
    for field in ("geom_size", "geom_friction", "body_pos", "jnt_stiffness"):
        np.testing.assert_array_equal(getattr(standard, field), getattr(legacy, field))
    assert standard.geom("test:Gfirst").id >= 0
    assert standard.geom("test:Glast").id >= 0


def test_legacy_pipe_forwards_geometry_and_contact_parameters():
    kwargs = {
        "inner_radius": 0.01,
        "outer_radius": 0.02,
        "length": 0.1,
        "resolution": 6,
        "friction": [0.2, 0.1, 0.01],
        "solref": [0.02, 1.0],
    }
    standard = mjxsim.pipe(**kwargs).compile()
    legacy = models.pipe(**kwargs).compile()
    for field in ("geom_size", "geom_pos", "geom_solref", "geom_friction"):
        np.testing.assert_array_equal(getattr(standard, field), getattr(legacy, field))
