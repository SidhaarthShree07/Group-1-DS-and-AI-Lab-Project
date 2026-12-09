"""Finds the detector stage and the model the job runner uses.

Author: Sidhaarth Shree

Detector stage (Sahilpreet's M6 task, plan Section 4): a module `src/service/detector_stage.py` with

    prepare(df, table_name) -> list of {"id", "row", "column", "prompt"}
                               (or a dict with "candidates" and optional "timings" {"detect": s, "context": s})
    finish(df, candidates, answers, mode) -> dict with "cells" (see API.md, /cells), optional "checks",
                               "warnings" and "timings" {"gate": s, "validate": s}

Both may take an extra keyword `rules_path` (the rule file the user uploaded, or None); it is passed only when the
function accepts it. `answers` is a dict: candidate id -> the model's answer.

CG_STAGES=auto uses that module and the model endpoint when both are available and the stand-in otherwise;
CG_STAGES=real never falls back; CG_STAGES=standin always uses the stand-in (for tests and front-end work).
"""
from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from typing import Callable, Optional

from . import standin
from .model_client import ModelClient, ModelUnavailable
from .settings import Settings


class StageUnavailable(RuntimeError):
    """The detector stage or the model is not installed or not configured."""


@dataclass
class Stages:
    prepare: Callable
    finish: Callable
    predict: Callable          # (prompts, progress) -> {id: answer}
    kind: str                  # "real" or "standin"
    note: str = ""
    client: Optional[ModelClient] = None   # the model client, so a job can give it a deadline


def _with_rules(fn: Callable, *args, rules_path: Optional[str] = None):
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "rules_path" in params or any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return fn(*args, rules_path=rules_path)
    return fn(*args)


def _real_module():
    try:
        return importlib.import_module("src.service.detector_stage")
    except ImportError:
        return None


def load(settings: Settings) -> Stages:
    mode = settings.stages
    if mode == "standin":
        return Stages(standin.prepare, standin.finish, standin.predict, "standin", "stand-in stages (CG_STAGES=standin)")
    mod = _real_module()
    missing = []
    if mod is None or not hasattr(mod, "prepare") or not hasattr(mod, "finish"):
        missing.append("the detector stage (src/service/detector_stage.py) is not installed")
    if not settings.model_url:
        missing.append("no model service is configured (CG_MODEL_URL)")
    if missing:
        if mode == "real":
            raise StageUnavailable("; ".join(missing))
        return Stages(standin.prepare, standin.finish, standin.predict, "standin", "stand-in stages: " + "; ".join(missing))
    client = ModelClient(settings.model_url, settings.model_token, settings.model_batch, settings.model_timeout_s)
    return Stages(
        prepare=lambda df, name, rules_path=None: _with_rules(mod.prepare, df, name, rules_path=rules_path),
        finish=lambda df, c, a, m, rules_path=None: _with_rules(mod.finish, df, c, a, m, rules_path=rules_path),
        predict=client.predict, kind="real", client=client)


__all__ = ["Stages", "StageUnavailable", "ModelUnavailable", "load"]
