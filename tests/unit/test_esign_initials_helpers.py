"""Unit tests for the initials helpers in the public e-sign endpoints."""

from types import SimpleNamespace

from src.api.v1.endpoints.public import (
    _all_signature_value_keys,
    _inject_overlay_signature_values,
    _inject_signature_field_values,
    _signature_value_keys,
)


def _initials_value_keys(*args, **kwargs):
    return _signature_value_keys(*args, field_types=("initials",), **kwargs)


_SIG = "data:image/png;base64,U0lH"
_INI = "data:image/png;base64,SU5J"


def _fields(*defs: dict) -> dict:
    return {
        "signer_roles": [
            {"role": "driver", "label": "Driver", "order": 1},
            {"role": "carrier", "label": "Carrier", "order": 2},
        ],
        "sections": [{"id": "s", "fields": list(defs)}],
    }


class TestInitialsValueKeys:
    def test_only_this_roles_initials(self):
        fields = _fields(
            {"id": "sig_1", "type": "signature", "signer_role": "driver"},
            {"id": "initials_1", "type": "initials", "signer_role": "driver"},
            {"id": "initials_2", "type": "initials", "signer_role": "carrier"},
            {"id": "initials_3", "type": "initials"},
        )

        assert _initials_value_keys(fields, None, "driver", include_unscoped=True) == [
            "initials_1",
            "initials_3",
        ]

    def test_unscoped_initials_only_for_first_signer(self):
        """Matches the render fallback, which stamps them with the first signer's."""
        fields = _fields(
            {"id": "initials_1", "type": "initials"},
            {"id": "initials_2", "type": "initials", "signer_role": "carrier"},
        )

        assert _initials_value_keys(
            fields, None, "carrier", include_unscoped=False
        ) == ["initials_2"]

    def test_overlay_role_used_when_def_has_none(self):
        fields = _fields({"id": "initials_1", "type": "initials"})
        overlay = {"signatures": {"initials_1": {"signer_role": "carrier"}}}

        assert (
            _initials_value_keys(fields, overlay, "driver", include_unscoped=True) == []
        )
        assert _initials_value_keys(
            fields, overlay, "carrier", include_unscoped=False
        ) == ["initials_1"]

    def test_overlay_placements_resolve_to_value_key(self):
        """Linked placements share a value_key; that key is what the renderer reads."""
        fields = _fields({"id": "initials", "type": "initials"})
        overlay = {
            "signatures": {
                "initials": {},
                "initials_p2": {"value_key": "initials"},
                "sig_1": {},
            }
        }

        assert _initials_value_keys(
            fields, overlay, "driver", include_unscoped=True
        ) == ["initials"]


class TestSignatureKeyScope:
    def test_signature_keys_are_scoped_by_role(self):
        fields = _fields(
            {"id": "driver_sig", "type": "signature", "signer_role": "driver"},
            {"id": "carrier_sig", "type": "signature", "signer_role": "carrier"},
            {"id": "carrier_ini", "type": "initials", "signer_role": "carrier"},
        )

        assert _signature_value_keys(fields, None, "driver", include_unscoped=True) == [
            "driver_sig"
        ]
        assert _all_signature_value_keys(fields, None) == {
            "driver_sig",
            "carrier_sig",
            "carrier_ini",
        }

    def test_unknown_role_is_treated_as_unscoped(self):
        """No signer_roles entry for the role: the renderer uses the first signer."""
        fields = {
            "sections": [
                {"fields": [{"id": "sig", "type": "signature", "signer_role": "x"}]}
            ]
        }

        assert _signature_value_keys(fields, None, "signer", include_unscoped=True) == [
            "sig"
        ]
        assert (
            _signature_value_keys(fields, None, "signer", include_unscoped=False) == []
        )

    def test_overlay_placement_without_def_is_a_signature_slot(self):
        overlay = {
            "signatures": {
                "carrier_box": {"signer_role": "carrier", "value_key": "carrier_v"},
                "driver_box": {"signer_role": "driver"},
            }
        }
        fields = _fields()

        assert _signature_value_keys(
            fields, overlay, "driver", include_unscoped=True
        ) == ["driver_box"]
        assert _all_signature_value_keys(fields, overlay) == {
            "carrier_box",
            "carrier_v",
            "driver_box",
        }


class TestOverlayInjection:
    def test_stored_initials_win_over_signature_fallback(self):
        signers = [SimpleNamespace(order=1, signature_data=_SIG)]
        overlay = {"signatures": {"sig_1": {}, "initials_1": {}}}
        values = {"initials_1": _INI}

        _inject_overlay_signature_values(values, signers, overlay)

        assert values == {"sig_1": _SIG, "initials_1": _INI}


class TestWeasyprintInjection:
    def test_stored_initials_rendered_as_img(self):
        signers = [SimpleNamespace(order=1, role="driver", signature_data=_SIG)]
        fields = _fields(
            {"id": "sig_1", "type": "signature"},
            {"id": "initials_1", "type": "initials"},
        )
        values = {"initials_1": _INI}

        _inject_signature_field_values(values, signers, fields)

        assert values["initials_1"].startswith("<img ")
        assert _INI in values["initials_1"]
        assert _SIG in values["sig_1"]

    def test_text_value_left_untouched(self):
        fields = _fields({"id": "initials_1", "type": "initials"})
        values = {"initials_1": "CRS"}

        _inject_signature_field_values(values, [], fields)

        assert values == {"initials_1": "CRS"}
