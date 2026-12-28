"""Detector for clean controls: a non-clean run that is neither candidate A nor B (both real in 0.35.0)."""
import __main__


def unexplained(spec, res):
    return res["status"] != "step_cap" and not (__main__.free_blocks(spec, res)
                                                 or __main__.zero_before_flush(spec, res))


DETECTORS = {"unexplained": unexplained}
