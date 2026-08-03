# -*- coding: utf-8 -*-
import json
import os

_FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def load_fixture(name: str) -> dict:
    with open(os.path.join(_FIXTURES_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def load_multi_frame_fixture(name: str) -> dict:
    return load_fixture(name)
