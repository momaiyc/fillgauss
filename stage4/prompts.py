"""Qualitative fill-state prompts used by the paper main model."""
from __future__ import annotations

import random


TRAIN_TEMPLATES = {
    "empty": [
        "The object is hit with a {striker} striker. It is a hollow, empty container.",
        "An impact from a {striker} tool on the empty, hollow object.",
        "Striking the hollow container using {striker}. It contains nothing inside.",
        "Sound of hitting a completely empty and hollow object with a {striker}.",
    ],
    "solid": [
        "The object is hit with a {striker} striker. It is a completely solid object.",
        "An impact from a {striker} tool on the solid material.",
        "Striking the solid, unhollowed object using {striker}.",
        "Sound of hitting a solid block with a {striker}.",
    ],
    1: [
        "The object is hit with a {striker} striker. It is a quarter full of {fill_mat}.",
        "An impact from a {striker} tool on the container, which is slightly filled with {fill_mat}.",
        "Striking the object containing a small amount of {fill_mat} using {striker}.",
    ],
    2: [
        "The object is hit with a {striker} striker. It is half full of {fill_mat}.",
        "An impact from a {striker} tool on the container, halfway filled with {fill_mat}.",
        "Striking the object, containing {fill_mat} up to the middle, using {striker}.",
    ],
    3: [
        "The object is hit with a {striker} striker. It is mostly full of {fill_mat}.",
        "An impact from a {striker} tool on the container, three-quarters filled with {fill_mat}.",
        "Striking the object, which is heavily filled with {fill_mat}, using {striker}.",
    ],
    4: [
        "The object is hit with a {striker} striker. It is completely full of {fill_mat}.",
        "An impact from a {striker} tool on the container, filled to the brim with {fill_mat}.",
        "Striking the object, fully packed with {fill_mat}, using {striker}.",
    ],
}


def _fields(record: dict) -> tuple[str, str, int]:
    striker = record.get("striker", "wood")
    fill_mat = record.get("fill_material", record.get("fill_mat", "none"))
    fill_level = int(record.get("fill_level", 0))
    return striker, fill_mat, fill_level


def build_train_prompt(record: dict) -> str:
    striker, fill_mat, fill_level = _fields(record)
    if fill_mat == "none":
        key = "empty" if fill_level == 0 else "solid"
        template = random.choice(TRAIN_TEMPLATES[key])
        return template.format(striker=striker)
    template = random.choice(TRAIN_TEMPLATES[fill_level])
    return template.format(striker=striker, fill_mat=fill_mat)


def build_infer_prompt(record: dict) -> str:
    striker, fill_mat, fill_level = _fields(record)
    if fill_mat == "none":
        if fill_level == 0:
            return f"The object is hit with a {striker} striker. It is a hollow, empty container."
        return f"The object is hit with a {striker} striker. It is a completely solid object."
    level_text = {
        1: f"a quarter full of {fill_mat}",
        2: f"half full of {fill_mat}",
        3: f"mostly full of {fill_mat}",
        4: f"completely full of {fill_mat}",
    }
    text = level_text.get(fill_level, f"filled with {fill_mat}")
    return f"The object is hit with a {striker} striker. It is {text}."
