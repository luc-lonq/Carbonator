"""Star rating and strains, from rosu-pp: close to osu!'s, which may have changed its algorithm since."""
import math

import rosu_pp_py as rosu


def stars(text):
    return round(rosu.Difficulty().calculate(rosu.Beatmap(content=text)).stars, 2)


def strains(text, objects):
    """How hard the map is, aim and speed together, section by section, and when the first section starts (in ms).
    As in osu!, the sections start from the second object: the first is the one the cursor comes from."""
    s = rosu.Difficulty().strains(rosu.Beatmap(content=text))
    first = objects[1]["t"] if len(objects) > 1 else 0
    return {"start": (math.ceil(first / s.section_length) - 1) * s.section_length, "section": s.section_length,
            "values": [round(a + b, 1) for a, b in zip(s.aim, s.speed)]}
