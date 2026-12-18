"""Star rating, from rosu-pp: close to osu!'s, which may have changed its algorithm since."""
import rosu_pp_py as rosu


def stars(text):
    return round(rosu.Difficulty().calculate(rosu.Beatmap(content=text)).stars, 2)
