"""Reject corrupt binary recordings even on lenient Python interpreters."""

import base64
import binascii
from pathlib import Path

import pytest
import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

REPO_ROOT = Path(__file__).resolve().parents[2]


def _binary_scalars(node):
    """Inspect YAML nodes without constructing recorded Python objects."""
    if isinstance(node, ScalarNode) and node.tag == "tag:yaml.org,2002:binary":
        yield node
    elif isinstance(node, MappingNode):
        for key, value in node.value:
            yield from _binary_scalars(key)
            yield from _binary_scalars(value)
    elif isinstance(node, SequenceNode):
        for child in node.value:
            yield from _binary_scalars(child)


def test_cassettes_have_valid_binary_scalars():
    """Hand edits must not leave concatenated padded base64 in any cassette."""
    cassettes = sorted((REPO_ROOT / "tests").glob("*/conformance/cassettes/**/*.yaml"))
    assert cassettes, "No conformance cassettes found"
    for cassette in cassettes:
        with cassette.open(encoding="utf-8") as stream:
            root = yaml.compose(stream, Loader=yaml.SafeLoader)
        for node in _binary_scalars(root):
            try:
                base64.b64decode("".join(node.value.split()), validate=True)
            except (ValueError, binascii.Error):
                # Report the location, never the potentially sensitive value.
                pytest.fail(
                    f"{cassette.relative_to(REPO_ROOT)}:{node.start_mark.line + 1}: "
                    "invalid base64 binary scalar",
                    pytrace=False,
                )
